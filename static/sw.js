/* Minimal service worker: network-first so the app always runs the latest
   code, falling back to cache only when offline. Never caches PHI in a way
   that outlives the session (Streamlit state itself lives on the server). */
const CACHE = "kgmu-asthma-v1";

self.addEventListener("install", (event) => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;               // never cache POST/WebSocket
  if (req.url.includes("/_stcore")) return;       // let Streamlit's socket pass
  event.respondWith(
    fetch(req)
      .then((res) => {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
        return res;
      })
      .catch(() => caches.match(req).then((r) => r || Response.error()))
  );
});
