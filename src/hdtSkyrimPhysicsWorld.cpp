#include "hdtSkyrimPhysicsWorld.h"
#include "PluginInterfaceImpl.h"
#include "WeatherManager.h"
#include "hdtPhysicsProfiler.h"

#include <LinearMath/btQuickprof.h>


#include <tbb/task_arena.h>
#include <thread>
#include <mutex>

// Modhold Core F2165 (18 Dec 2026): LOGGING ONLY. Five players' games froze with the main thread inside m_tasks.wait() in
// ProcessEvent(FrameSyncEvent) while every TBB worker slept. These counters and the watcher change no behaviour; they say whether
// the never-ending wait has a physics step that was queued and never started (a lost task) or one that started and never finished.
namespace hdt::hangdiag
{
	std::atomic<std::uint64_t> runs{ 0 }, entered{ 0 }, left{ 0 }, exceptions{ 0 };
	std::atomic<std::uint32_t> runTid{ 0 };
	std::atomic<int> runArena{ -2 };
	std::atomic<bool> runSuspended{ false }, runLoading{ false };
	std::atomic<std::int64_t> waitStart{ 0 };  // QPC ticks of the FrameSync wait in progress, 0 = none
	std::atomic<std::uint32_t> waitTid{ 0 };
	std::atomic<int> waitArena{ -2 };
	std::atomic<std::uint64_t> waitRuns{ 0 }, waitEntered{ 0 }, waitLeft{ 0 };
	std::atomic<bool> waitSuspended{ false }, waitLoading{ false }, reported{ false };
	std::once_flag watcherOnce;

	static std::int64_t now()
	{
		LARGE_INTEGER t;
		QueryPerformanceCounter(&t);
		return t.QuadPart;
	}
	static double seconds(std::int64_t ticks)
	{
		LARGE_INTEGER f;
		QueryPerformanceFrequency(&f);
		return static_cast<double>(ticks) / static_cast<double>(f.QuadPart);
	}
	static void startWatcher()
	{
		// one thread, asleep except once a second; it writes only when a FrameSync wait has lasted 10 s (the game is then frozen)
		std::call_once(watcherOnce, [] {
			std::thread([] {
				for (;;) {
					Sleep(1000);
					const auto s = waitStart.load();
					if (!s || reported.load() || seconds(now() - s) < 10.0)
						continue;
					reported = true;
					logger::critical(
						"[F2165 hang] FrameSync wait running {:.0f}s on thread {} (arena slot {}): at wait runs={} entered={} left={}; now runs={} entered={} left={} exceptions={}; last run() on thread {} (arena slot {}), suspended={} loading={}; at wait suspended={} loading={}",
						seconds(now() - s), waitTid.load(), waitArena.load(), waitRuns.load(), waitEntered.load(), waitLeft.load(),
						runs.load(), entered.load(), left.load(), exceptions.load(), runTid.load(), runArena.load(), runSuspended.load(),
						runLoading.load(), waitSuspended.load(), waitLoading.load());
					spdlog::default_logger()->flush();
				}
			}).detach();
		});
	}
}

namespace hdt
{
	static const float* timeStamp = (float*)0x12E355C;

	SkyrimPhysicsWorld::SkyrimPhysicsWorld(void)
	{
		gDisableDeactivation = true;
		setGravity(btVector3(0, 0, -9.8f * scaleSkyrim));

		// https://github.com/bulletphysics/bullet3/blob/master/src/BulletDynamics/ConstraintSolver/btContactSolverInfo.h

		getSolverInfo().m_friction = 0;

		// This should be enabled by default, but just for clarity I put it here too
		getSolverInfo().m_splitImpulse = true;

		// Set a very low threshold so even micro-penetrations use Split Impulse
		// Too low might cause weird visuals - default is -0.04f
		getSolverInfo().m_splitImpulsePenetrationThreshold = -0.01f;

		// Default ERP2 is 0.2
		// From Bullet: error reduction for non-contact constraints
		getSolverInfo().m_erp2 = 0.15f;

		// constraint force mixing for contacts and non-contacts
		// Adds "sponginess" to collisions to absorb the constant recalculations
		// Default is 0
		getSolverInfo().m_globalCfm = 0.001f;

		// Ignore Bounciness (Restitution) on slow micro-collisions
		// If objects are moving slower than this, they will not bounce at all.
		// The default is 0.2f, but putting this here since it's very noteworthy!
		getSolverInfo().m_restitutionVelocityThreshold = 0.2f;

		// Default is = SOLVER_USE_WARMSTARTING | SOLVER_SIMD;
		// But we don't even use warm starts since we delete the manifolds every frame
		// SOLVER_SIMD nets a small performance uplift
		// SOLVER_RANDMIZE_ORDER is also possible, but I clocked a pretty heavy performance hit. Maybe make it a config option
		getSolverInfo().m_solverMode = SOLVER_SIMD;
		getSolverInfo().m_leastSquaresResidualThreshold = 0.0001f;

		m_averageInterval = m_timeTick;
		m_accumulatedInterval = 0;
	}

	void SkyrimPhysicsWorld::setProfilerCapture(bool a_enabled, std::uint64_t a_sampleFrames, std::uint64_t a_printFrames)
	{
		auto simulationLock = lockSimulation();
		physicsprofiler::setCapture(a_enabled, a_sampleFrames, a_printFrames);
	}

	SkyrimPhysicsWorld::~SkyrimPhysicsWorld(void) noexcept
	{
	}

	//void hdtSkyrimPhysicsWorld::suspend()
	//{
	//	m_suspended++;
	//}

	//void hdtSkyrimPhysicsWorld::resume()
	//{
	//	--m_suspended;
	//}

	//void hdtSkyrimPhysicsWorld::switchToSeperateClock()
	//{
	//	m_lock.lock();
	//	m_useSeperatedClock = true;
	//	m_timeLastUpdate = clock()*0.001;
	//	m_lock.unlock();
	//}

	//void hdtSkyrimPhysicsWorld::switchToInternalClock()
	//{
	//	m_lock.lock();
	//	m_useSeperatedClock = false;
	//	m_timeLastUpdate = *timeStamp;
	//	m_lock.unlock();
	//}

	SkyrimPhysicsWorld* SkyrimPhysicsWorld::get()
	{
		static SkyrimPhysicsWorld g_World;
		return &g_World;
	}

	void SkyrimPhysicsWorld::doUpdate(float interval)
	{
		_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);

		// Time passed since last computation
		m_accumulatedInterval += interval;

		// Exponential average - becomes the tick; the tick equals the average interval when the interval is stable.
		m_averageInterval += (interval - m_averageInterval) * .125f;

		// No need to calculate physics if there is no active skeleton.
		if (!disabled && hdt::ActorManager::instance()->activeSkeletons) {
			// The tick is the given time for each computation substep. We set it to the average fps
			// to have one average computation each frame when everything is usual.
			// In case of poor fps, we set it to the configured minimum engine value (60 Hz),
			// to still allow a physics with max increments of 1/60s.
			const auto tick = std::min(m_averageInterval, m_timeTick);

			// No need to calculate physics when too little time has passed (time exceptionally short since last computation).
			// This magic value directly impacts the number of computations and the time cost of the mod...
			if (m_accumulatedInterval * 2.0f > tick) {
				// The interval is limited to a configurable number of substeps, by default 4.
				// Additional substeps happens when there is a very sudden slowdown, or when fps is lower than min-fps,
				// we have to compute for the passed time we haven't computed.
				// n substeps means that when instant fps is n times lower than usual current fps, we stop computing.
				// So, we guarantee no jitter for fps greater than min-fps / maxSubsteps.
				// For example, if min-fps = 60 and maxSubsteps = 4, we guarantee no jitter for 15+ fps,
				// at the cost of additional simulations.
				const auto remainingTimeStep = std::min(m_accumulatedInterval, tick * m_maxSubSteps);

				readTransform(remainingTimeStep);

				m_resetPc -= m_resetPc > 0;

				hangdiag::startWatcher();
				hangdiag::runs++;
				hangdiag::runTid = GetCurrentThreadId();
				hangdiag::runArena = tbb::this_task_arena::current_thread_index();
				hangdiag::runSuspended = m_suspended.load();
				hangdiag::runLoading = m_loading.load();
				m_tasks.run([this, interval, tick, remainingTimeStep] {
					hangdiag::entered++;
					struct Leave
					{
						~Leave() { hangdiag::left++; }
					} leave;
					try {
						doUpdate2ndStep(interval, tick, remainingTimeStep);
					} catch (const std::exception& ex) {
						hangdiag::exceptions++;
						logger::critical("[F2165] exception left the physics step: {}", ex.what());
						spdlog::default_logger()->flush();
						throw;
					} catch (...) {
						hangdiag::exceptions++;
						logger::critical("[F2165] unknown exception left the physics step");
						spdlog::default_logger()->flush();
						throw;
					}
				});
			}
		}
	}

	void SkyrimPhysicsWorld::doUpdate2ndStep(float, const float tick, const float remainingTimeStep)
	{
		if (m_suspended)
			return;

		std::lock_guard<decltype(m_lock)> l(m_lock);

		_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);

		LARGE_INTEGER ticks;
		int64_t startTime = 0;
		if (m_doMetrics) {
			QueryPerformanceCounter(&ticks);
			startTime = ticks.QuadPart;
		}

		g_pluginInterface.onPreStep({ getCollisionObjectArray(), remainingTimeStep });

		{
			BT_PROFILE("HDTSMP_doUpdate2ndStep");
			updateActiveState();
			auto offset = applyTranslationOffset();
			stepSimulation(remainingTimeStep, 0, tick);
			restoreTranslationOffset(offset);
			m_accumulatedInterval = 0;
			m_pendingTransformUpdate = true;
		}

		g_pluginInterface.onPostStep({ getCollisionObjectArray(), remainingTimeStep });

		if (m_doMetrics) {
			QueryPerformanceCounter(&ticks);
			int64_t endTime = ticks.QuadPart;
			QueryPerformanceFrequency(&ticks);
			// float ticks_per_ms = static_cast<float>(ticks.QuadPart) * 1e-3;
			float lastProcessingTime = (endTime - startTime) / static_cast<float>(ticks.QuadPart) * 1e3f;
			m_2ndStepAverageProcessingTime = (m_2ndStepAverageProcessingTime + lastProcessingTime) * 0.5f;
		}

		physicsprofiler::advanceFrame();
	}


	void SkyrimPhysicsWorld::frameSyncWait()
	{
		// F2165 logging only: the same m_tasks.wait() as before, with a snapshot for the watcher and a line if it took over 2 s
		hangdiag::waitTid = GetCurrentThreadId();
		hangdiag::waitArena = tbb::this_task_arena::current_thread_index();
		hangdiag::waitRuns = hangdiag::runs.load();
		hangdiag::waitEntered = hangdiag::entered.load();
		hangdiag::waitLeft = hangdiag::left.load();
		hangdiag::waitSuspended = m_suspended.load();
		hangdiag::waitLoading = m_loading.load();
		const auto t0 = hangdiag::now();
		hangdiag::waitStart = t0;
		m_tasks.wait();
		hangdiag::waitStart = 0;
		const auto took = hangdiag::seconds(hangdiag::now() - t0);
		if (took > 2.0 || hangdiag::reported.load()) {
			logger::warn("[F2165] FrameSync wait returned after {:.1f}s: runs={} entered={} left={} exceptions={}", took,
				hangdiag::runs.load(), hangdiag::entered.load(), hangdiag::left.load(), hangdiag::exceptions.load());
			spdlog::default_logger()->flush();
			hangdiag::reported = false;
		}
	}

	std::unique_lock<std::mutex> SkyrimPhysicsWorld::lockSimulation()
	{
		frameSyncWait();  // Modhold Core F2165: the same wait, with the log
		return std::unique_lock(m_lock);
	}

	btVector3 SkyrimPhysicsWorld::applyTranslationOffset()
	{
		btVector3 center;
		center.setZero();
		int count = 0;
		for (int i = 0; i < m_collisionObjects.size(); ++i) {
			auto rig = btRigidBody::upcast(m_collisionObjects[i]);
			if (rig) {
				center += rig->getWorldTransform().getOrigin();
				++count;
			}
		}

		if (count > 0) {
			center /= static_cast<btScalar>(count);
			for (int i = 0; i < m_collisionObjects.size(); ++i) {
				auto rig = btRigidBody::upcast(m_collisionObjects[i]);
				if (rig)
					rig->getWorldTransform().getOrigin() -= center;
			}
		}
		return center;
	}

	void SkyrimPhysicsWorld::restoreTranslationOffset(const btVector3& offset)
	{
		for (int i = 0; i < m_collisionObjects.size(); ++i) {
			auto rig = btRigidBody::upcast(m_collisionObjects[i]);
			if (rig) {
				rig->getWorldTransform().getOrigin() += offset;
			}
		}
	}

	void SkyrimPhysicsWorld::setWind(const RE::NiPoint3& a_point, float a_scale, uint32_t a_smoothingSamples)
	{
		if (a_smoothingSamples == 0) {
			logger::error("setWind a_smoothingSamples must be > 0; values ignored");
			return;
		}
		const auto oldValueWeight = a_smoothingSamples - 1;
		if (!btFuzzyZero((m_windSpeed - btVector3(a_point.x, a_point.y, a_point.z)).length())) {
			m_windSpeed.setValue((oldValueWeight * m_windSpeed.getX() + a_point.x * a_scale) / a_smoothingSamples, (oldValueWeight * m_windSpeed.getY() + a_point.y * a_scale) / a_smoothingSamples, (oldValueWeight * m_windSpeed.getZ() + a_point.z * a_scale) / a_smoothingSamples);
			logger::debug(
				"Wind Speed now ({:.2f}, {:.2f}, {:.2f}), target ({:.2f}, {:.2f}, {:.2f}) using {} samples.",
				m_windSpeed.getX(),
				m_windSpeed.getY(),
				m_windSpeed.getZ(),
				a_point.x * a_scale,
				a_point.y * a_scale,
				a_point.z * a_scale,
				a_smoothingSamples);
		}
	}

	void SkyrimPhysicsWorld::updateActiveState()
	{
		struct Group
		{
			std::unordered_set<RE::BSFixedString> tags;
			std::unordered_map<RE::BSFixedString, std::vector<SkyrimBody*>> list;
		};

		std::unordered_map<RE::NiNode*, Group> maps;

		RE::BSFixedString invalidString;
		for (auto& i : m_systems) {
			auto system = static_cast<SkyrimSystem*>(i.get());
			auto& map = maps[system->m_skeleton.get()];
			for (auto& j : system->meshes()) {
				auto shape = static_cast<SkyrimBody*>(j.get());
				if (!shape)
					continue;

				if (shape->m_disableTag == invalidString) {
					for (auto& k : shape->m_tags)
						map.tags.insert(k);
				} else {
					map.list[shape->m_disableTag].push_back(shape);
				}
			}
		}

		for (auto& i : maps) {
			for (auto& j : i.second.list) {
				if (i.second.tags.find(j.first) != i.second.tags.end()) {
					for (auto& k : j.second)
						k->m_disabled = true;
				} else if (j.second.size()) {
					std::sort(j.second.begin(), j.second.end(), [](SkyrimBody* a, SkyrimBody* b) {
						if (a->m_disablePriority != b->m_disablePriority)
							return a->m_disablePriority > b->m_disablePriority;
						return a < b;
					});

					for (auto& k : j.second)
						k->m_disabled = true;
					j.second[0]->m_disabled = false;
				}
			}
		}
	}

	void SkyrimPhysicsWorld::addSkinnedMeshSystem(SkinnedMeshSystem* system)
	{
		std::lock_guard<decltype(m_lock)> l(m_lock);
		auto s = dynamic_cast<SkyrimSystem*>(system);
		if (!s)
			return;

		s->m_initialized = false;
		SkinnedMeshWorld::addSkinnedMeshSystem(system);
	}

	void SkyrimPhysicsWorld::removeSkinnedMeshSystem(SkinnedMeshSystem* system)
	{
		std::lock_guard<decltype(m_lock)> l(m_lock);

		SkinnedMeshWorld::removeSkinnedMeshSystem(system);
	}

	void SkyrimPhysicsWorld::removeSystemByNode(void* root)
	{
		std::lock_guard<decltype(m_lock)> l(m_lock);

		for (int i = 0; i < m_systems.size();) {
			RE::BSTSmartPointer<SkyrimSystem> s = hdt::make_smart(dynamic_cast<SkyrimSystem*>(m_systems[i].get()));
			if (s && s->m_skeleton == root) {
				SkinnedMeshWorld::removeSkinnedMeshSystem(s.get());
			}

			else
				++i;
		}
	}

	void SkyrimPhysicsWorld::resetSystems()
	{
		std::lock_guard<decltype(m_lock)> l(m_lock);
		for (auto& i : m_systems)
			i->readTransform(i->prepareForRead(RESET_PHYSICS));
	}

	RE::BSEventNotifyControl SkyrimPhysicsWorld::ProcessEvent(const Events::FrameEvent* e, RE::BSTEventSource<Events::FrameEvent>*)
	{
		auto mm = RE::UI::GetSingleton();

		if ((e->gamePaused || mm->GameIsPaused()) && !m_suspended) {
			suspend();
		} else if (!(e->gamePaused || mm->GameIsPaused()) && m_suspended) {
			resume();
		}

		if (m_enableWind) {
			WeatherManager::runWeatherTick(RE::GetSecondsSinceLastFrame());
		}

		LARGE_INTEGER ticks;
		int64_t startTime = 0;
		int64_t endTime = 0;
		if (m_doMetrics) {
			QueryPerformanceCounter(&ticks);
			startTime = ticks.QuadPart;
		}

		std::lock_guard<decltype(m_lock)> l(m_lock);

		float interval = (m_useRealTime ? RE::BSTimer::GetSingleton()->realTimeDelta : RE::BSTimer::GetSingleton()->delta);

		if (interval > FLT_EPSILON && !m_suspended && !m_systems.empty()) {
			doUpdate(interval);
		} else if (m_suspended && !m_loading) {
			writeTransform();
		}

		if (m_doMetrics) {
			QueryPerformanceCounter(&ticks);
			endTime = ticks.QuadPart;
			QueryPerformanceFrequency(&ticks);
			// float ticks_per_ms = static_cast<float>(ticks.QuadPart) * 1e-3;
			m_SMPProcessingTimeInMainLoop = (endTime - startTime) / static_cast<float>(ticks.QuadPart) * 1e3f;
		}

		return RE::BSEventNotifyControl::kContinue;
	}

	RE::BSEventNotifyControl SkyrimPhysicsWorld::ProcessEvent(const Events::FrameSyncEvent*, RE::BSTEventSource<Events::FrameSyncEvent>*)
	{
		if (m_doMetrics) {
			LARGE_INTEGER ticks, freq;
			QueryPerformanceCounter(&ticks);
			int64_t t0 = ticks.QuadPart;

			frameSyncWait();

			QueryPerformanceCounter(&ticks);
			int64_t t1 = ticks.QuadPart;

			if (m_pendingTransformUpdate) {
				std::lock_guard<decltype(m_lock)> l(m_lock);
				writeTransform();
				m_pendingTransformUpdate = false;
			}

			QueryPerformanceCounter(&ticks);
			int64_t t2 = ticks.QuadPart;
			QueryPerformanceFrequency(&freq);
			float f = static_cast<float>(freq.QuadPart);

			float instWaitTime = (t1 - t0) / f * 1000.0f;
			float instWriteTime = (t2 - t1) / f * 1000.0f;
			float instSetupTime = m_SMPProcessingTimeInMainLoop;

			float instFpsImpact = instSetupTime + instWaitTime + instWriteTime;

			m_averageSMPProcessingTimeInMainLoop = (m_averageSMPProcessingTimeInMainLoop * (m_sampleSize - 1) + instFpsImpact) / m_sampleSize;

			// Smooth the individual components for logging so the math adds up perfectly visually. Kept in
			// members (not function-local static variables) so the in-game Perf tab / overlay can read the live breakdown.
			float& avgSetupTime = m_avgSetupMs;
			float& avgWaitTime = m_avgWaitMs;
			float& avgWriteTime = m_avgWriteMs;

			avgSetupTime = (avgSetupTime * (m_sampleSize - 1) + instSetupTime) / m_sampleSize;
			avgWaitTime = (avgWaitTime * (m_sampleSize - 1) + instWaitTime) / m_sampleSize;
			avgWriteTime = (avgWriteTime * (m_sampleSize - 1) + instWriteTime) / m_sampleSize;

			// The background thread's math time (this is already smoothed in doUpdate2ndStep)
			float avgBackgroundCalcTime = m_2ndStepAverageProcessingTime;

			// How much of that background math was successfully hidden?
			float avgHiddenTime = std::max(0.0f, avgBackgroundCalcTime - avgWaitTime);

			float avgTotalCpuWork = avgSetupTime + avgBackgroundCalcTime + avgWriteTime;

			logger::info(
				"[SMP Metrics] Avg Frame-time Impact: {:.2f}ms (Setup: {:.2f}, Wait: {:.2f}, Apply: {:.2f}) | Avg Hidden Time: {:.2f}ms | Avg Total CPU Work: {:.2f}ms",
				m_averageSMPProcessingTimeInMainLoop,  // This will exactly equal Setup + Wait + Apply
				avgSetupTime,
				avgWaitTime,
				avgWriteTime,
				avgHiddenTime,
				avgTotalCpuWork);
		} else {
			frameSyncWait();
			if (m_pendingTransformUpdate) {
				std::lock_guard<decltype(m_lock)> l(m_lock);
				writeTransform();
				m_pendingTransformUpdate = false;
			}
		}

		return RE::BSEventNotifyControl::kContinue;
	}

	RE::BSEventNotifyControl SkyrimPhysicsWorld::ProcessEvent(const Events::ShutdownEvent*, RE::BSTEventSource<Events::ShutdownEvent>*)
	{
		while (m_systems.size()) {
			SkinnedMeshWorld::removeSkinnedMeshSystem(m_systems.back().get());
		}

		m_tasks.wait();

		return RE::BSEventNotifyControl::kContinue;
	}

	RE::BSEventNotifyControl SkyrimPhysicsWorld::ProcessEvent(const SKSE::CameraEvent* evn, RE::BSTEventSource<SKSE::CameraEvent>*)
	{
		if (evn && evn->oldState && evn->newState) {
			if (evn->oldState->id == RE::CameraState::kFirstPerson && evn->newState->id == RE::CameraState::kThirdPerson) {
				m_resetPc = 3;
			}
		}

		return RE::BSEventNotifyControl::kContinue;
	}
}
