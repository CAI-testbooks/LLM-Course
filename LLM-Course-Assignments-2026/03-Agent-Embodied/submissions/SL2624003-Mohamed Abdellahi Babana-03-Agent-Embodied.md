# CrazyTask progress update

Mohamed Abdellahi Babana · SL2624003 · Track 03: Agent and Embodied Intelligence · December 7, 2026

Project code: https://github.com/Horma-mohamed/CrazyTask

## Aim

CrazyTask aims to let a simulated Crazyflie carry out a natural-language search Task. A perception model interprets camera observations, a planner selects one high-level action at a time, and a local safety gate checks each action before CrazySim receives it.

## Progress

The Python harness, simulator adapter, camera relay, action checks, recovery path, and run records are implemented. Eighteen software checks pass across mission input, agent decisions, safety, model transport, and supervised commands. These checks use mocks and do not demonstrate flight.

CrazySim has provided live telemetry and camera frames. Separate flight checks have achieved takeoff; one reached about 0.52 m before crashing during horizontal travel. No complete takeoff, waypoint, return, and landing route has succeeded yet.

A local Ollama `llama3` model returned structured actions for spoken-style commands. With the mock drone, it commanded takeoff and a 0.4 m rightward move through the local safety gate. This confirms the text command path, not an LLM-controlled CrazySim flight. The installed local models are text-only, so visual perception still needs an image-capable model.

## Next

Diagnose hover and horizontal-flight stability in CrazySim, then connect and evaluate the visual perception model. Once the simulator route is reliable, test complete agent missions and report outcomes from recorded live runs.
