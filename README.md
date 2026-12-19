# SENTINEL 3D — Vercel + persistent AI engine deployment

This package is a deployment adaptation of the uploaded `app(9).py`.

## Architecture

- `vercel/` is a small FastAPI gateway deployed on Vercel. It forwards the existing API routes to the Python engine and injects a server-side secret.
- `backend/` contains the adapted original YOLO26 + InsightFace engine. Run this as a persistent Docker container (preferably on a GPU-capable host).
- `browser/` contains the browser camera uploader and optional local Arduino serial bridge.

**The AI engine is not executed inside Vercel.** Vercel Functions are request-driven, have finite execution durations, and their instances can be archived. The uploaded app starts a continuous processing thread and keeps mutable camera/tracking state in memory, so moving that process into a serverless function would make surveillance unreliable. Vercel documents the function lifecycle, finite duration, and storage constraints here:

- https://vercel.com/docs/functions
- https://vercel.com/docs/functions/limitations
- https://vercel.com/docs/frameworks/backend/fastapi

## Preserved engine functionality

The backend still uses the existing detection / segmentation, face embeddings and known-person matching, age/gender estimate fallback, multi-camera support, track association, selected-person crop and transparent segmentation, known/unknown and animal events, CSV logging, enrollment/deletion, status APIs, and Arduino state protocol.

The adaptation adds:

1. Browser frame ingestion at `POST /api/frame/{camera}` so a camera attached to the device using the dashboard can feed the remote engine.
2. A `/healthz` container health endpoint.
3. Shared-secret authentication between the Vercel gateway and the engine.
4. A local Arduino bridge for a USB board attached to the user's computer.
5. Persistent Docker volume mounting for the existing JSON/CSV/image data folder.

## Deploy the Python engine first

1. Build and deploy the `backend/` folder as a Docker container on a persistent service. A GPU-capable container host is recommended for real-time YOLO + InsightFace processing.
2. Set the environment variable `SENTINEL_API_KEY` on that container to a long random secret (at least 32 random characters).
3. Expose container port `8000` over HTTPS. The backend's `/healthz` endpoint should return `{"ok":true,"service":"sentinel-engine"}`.
4. Mount a persistent volume at `/app/sentinel_3d_data`. Without this volume, enrolled people, saved images, and CSV history may be lost when the container is recreated.
5. The Docker command starts the engine with `--rgb browser --no-voice`. Use browser input for the client's camera and browser speech alerts. For a camera physically attached to the server instead, change `--rgb browser` to `--rgb 0` (or an RTSP/video source).

For a Docker deployment, copy `backend/.env.example` to `backend/.env`, set `SENTINEL_API_KEY`, then run:

```bash
docker compose up --build -d
```

Do not expose port 8000 to the public internet without TLS and the secret. In production, place the container behind HTTPS.

## Deploy the Vercel gateway

1. Import this package/repository into Vercel.
2. Set the Vercel **Root Directory** to `vercel/`.
3. Vercel will detect the Python FastAPI app in `index.py` and install `requirements.txt`.
4. Add these Vercel Environment Variables:

   - `BACKEND_URL` = the HTTPS base URL of the persistent Python container, without a trailing slash.
   - `BACKEND_API_KEY` = exactly the same secret as `SENTINEL_API_KEY` on the container.
   - `FRONTEND_ORIGINS` = your frontend's exact origin, such as `https://your-dashboard.vercel.app`.

5. Redeploy the gateway after adding environment variables.
6. Test `https://YOUR-GATEWAY.vercel.app/_gateway/health` and `https://YOUR-GATEWAY.vercel.app/api/health`.

The gateway does not store your secret in browser code. The dashboard should send its API calls to the Vercel gateway URL, not directly to the container URL.

## Connect the existing frontend camera

The uploaded file is the Python backend; it does not include your frontend source. The browser helper is in `browser/sentinel-camera.js`.

Set the gateway URL in the frontend's Vercel project environment variables. Use the variable prefix that matches your frontend framework:

```env
# Vite / React
VITE_SENTINEL_API_BASE_URL=https://YOUR-GATEWAY.vercel.app

# Next.js (use this instead for Next.js)
NEXT_PUBLIC_SENTINEL_API_BASE_URL=https://YOUR-GATEWAY.vercel.app
```

Import the helper in the camera/dashboard component:

```javascript
import { createSentinelCameraBridge, fetchSentinelSnapshot, startSentinelVoiceAlerts } from "./sentinel-camera.js";

const apiBase = import.meta.env.VITE_SENTINEL_API_BASE_URL;
const cameraBridge = createSentinelCameraBridge(apiBase);

// Start browser-side announcements once the user has interacted with the page:
const stopVoiceAlerts = startSentinelVoiceAlerts(apiBase);

// After the user clicks Start:
await cameraBridge.start(videoElement, "rgb", {
  intervalMs: 2000,          // start conservatively; lower only after load/rate-limit testing
  outputElement: annotatedImageElement,
});

// To stop:
await cameraBridge.stop();

// Each successful camera upload returns the annotated JPEG and updates annotatedImageElement.
// fetchSentinelSnapshot() remains available for an occasional manual refresh.
```

Camera permissions require HTTPS (the Vercel URL provides HTTPS) and user approval. The browser sends JPEG frames to the backend; it does not give the cloud server direct access to a laptop/phone camera. The `/api/start` endpoint now acknowledges startup immediately while the cloud container loads the models in its own background thread, avoiding the Vercel request timeout. The helper starts at one frame every two seconds and returns the annotated JPEG in the same response, avoiding a second request for every image. Increase the rate (for example 500–1000 ms) only after checking GPU load, network quality, and any shared-host request limits.

The existing frontend should continue calling the same API paths (`/api/status`, `/api/start`, `/api/select`, `/api/selected`, `/api/save_selected`, `/api/people`, `/api/events`, `/api/events/csv`, and `/api/snapshot/rgb`) but use the gateway URL as its API base.

## Voice alerts

`pyttsx3` speaks on the machine running the Python process, not on the user's phone/laptop. The Docker command disables server-side voice. To preserve audible alerts on each user's device, use `startSentinelVoiceAlerts()` from `browser/sentinel-camera.js`; it watches `/api/events` and calls the browser SpeechSynthesis API for new `Unknown person detected` events. The browser will follow its own sound/autoplay permissions.

## Arduino

A cloud container cannot open `COM3` or any USB device connected to your personal computer. To use the board attached to the user's computer, run `browser/arduino_bridge.py` on that computer:

```bash
pip install pyserial requests
python arduino_bridge.py --api https://YOUR-GATEWAY.vercel.app --port COM3
```

Use the correct local port for that computer. Keep the Arduino sketch's 9600-baud protocol (`0`, `1`, `2`, `3`) unchanged. If the board is physically attached to the cloud server, you can instead configure its serial device directly in the container, but ordinary managed cloud containers do not expose arbitrary local USB ports.

## Important Vercel constraint

Do not use the endless `/stream/{camera}` MJPEG stream through Vercel for the main dashboard. Vercel Functions have finite maximum durations, so this cannot be an unlimited video connection. The browser helper uploads camera frames and the dashboard should poll the short `/api/snapshot/{camera}` endpoint for annotated images. For lower latency at high frame rates, use a dedicated WebRTC/video service or connect directly to the persistent backend with an authenticated realtime channel.

## API security and persistence

The backend requires `SENTINEL_API_KEY` for all routes except `/healthz`; the Vercel gateway injects `x-sentinel-api-key`. Do not put `BACKEND_API_KEY` or `SENTINEL_API_KEY` in `VITE_*` variables or frontend JavaScript. The backend's `sentinel_3d_data` folder must be mounted to durable storage.

## Files

- `vercel/index.py` — Vercel FastAPI reverse proxy
- `backend/app.py` — adapted original engine
- `backend/Dockerfile` / `docker-compose.yml` — persistent service deployment
- `browser/sentinel-camera.js` — camera input and snapshot helper
- `browser/arduino_bridge.py` — optional local USB serial bridge
