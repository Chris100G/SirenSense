# Deployment

## Run locally

```powershell
cd C:\Users\<user>\Desktop\SirenSense-main\SirenSense-main
python -m http.server 8000
```

Open `http://localhost:8000`. Localhost is a secure context for microphone testing.

## GitHub Pages

The existing workflow publishes the repository root on pushes to `main` and supports manual dispatch.

1. Push this repository to GitHub on branch `main`.
2. Open repository **Settings > Pages**.
3. Set **Source** to **GitHub Actions**.
4. Run or wait for **Deploy SirenSense to GitHub Pages**.
5. Open the emitted Pages URL.

GitHub Pages in this session could not be deployed because no Git executable or repository remote credentials were available.

## Cache behavior

The service worker uses a named, versioned app-shell cache. It caches same-origin resources as requested. Update the cache name whenever app-shell assets materially change. Model weights should be cached after a model is selected and successfully downloaded, not installed as mandatory startup downloads.
