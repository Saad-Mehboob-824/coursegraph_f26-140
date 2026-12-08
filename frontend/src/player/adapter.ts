// One interface over the two video sources: a YouTube video (the IFrame Player API, with
// the native controls turned off so the page draws its own) and a local file (<video>).
// The page only ever talks to this interface, so the sync logic is the same for both.
import type { GraphVideo } from "../api";

export interface PlayerHandlers {
  onTime: (seconds: number) => void;       // about four times a second while playing
  onState: (playing: boolean) => void;
  onEnded: () => void;
  onReady: (duration: number) => void;
}

export interface PlayerAdapter {
  readonly kind: "youtube" | "file";
  load(video: GraphVideo, start: number, autoplay: boolean): void;
  play(): void;
  pause(): void;
  seek(seconds: number): void;
  currentTime(): number;
  duration(): number;
  setRate(rate: number): void;
  isPlaying(): boolean;
  destroy(): void;
}

/* ---------------- YouTube ---------------- */

declare global {
  interface Window {
    YT?: { Player: new (el: HTMLElement, opts: unknown) => YTPlayer; PlayerState: Record<string, number> };
    onYouTubeIframeAPIReady?: () => void;
  }
}

interface YTPlayer {
  loadVideoById(opts: { videoId: string; startSeconds?: number }): void;
  cueVideoById(opts: { videoId: string; startSeconds?: number }): void;
  playVideo(): void;
  pauseVideo(): void;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  getCurrentTime(): number;
  getDuration(): number;
  getPlayerState(): number;
  setPlaybackRate(rate: number): void;
  destroy(): void;
}

let apiPromise: Promise<void> | null = null;

/** Load https://www.youtube.com/iframe_api once. */
export function loadYouTubeApi(): Promise<void> {
  if (window.YT?.Player) return Promise.resolve();
  if (apiPromise) return apiPromise;
  apiPromise = new Promise<void>((resolve, reject) => {
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => { prev?.(); resolve(); };
    const s = document.createElement("script");
    s.src = "https://www.youtube.com/iframe_api";
    s.async = true;
    s.onerror = () => reject(new Error("The YouTube player script could not be loaded."));
    document.head.appendChild(s);
    window.setTimeout(() => reject(new Error("The YouTube player did not answer in time.")), 15000);
  });
  return apiPromise;
}

class YouTubeAdapter implements PlayerAdapter {
  readonly kind = "youtube" as const;
  private player: YTPlayer | null = null;
  private timer: number | undefined;
  private ready = false;
  private pending: { videoId: string; start: number; autoplay: boolean } | null = null;
  private playing = false;
  private rate = 1;

  constructor(private host: HTMLElement, private handlers: PlayerHandlers) {
    const el = document.createElement("div");
    host.appendChild(el);
    loadYouTubeApi().then(() => {
      this.player = new window.YT!.Player(el, {
        width: "100%", height: "100%",
        playerVars: { controls: 0, rel: 0, modestbranding: 1, disablekb: 1, playsinline: 1, iv_load_policy: 3,
          fs: 0, origin: location.origin },
        events: {
          onReady: () => {
            this.ready = true;
            if (this.pending) { const p = this.pending; this.pending = null; this.load({ id: p.videoId } as GraphVideo, p.start, p.autoplay); }
          },
          onStateChange: (e: { data: number }) => {
            const S = window.YT!.PlayerState;
            if (e.data === S.PLAYING) { this.playing = true; this.handlers.onState(true); this.handlers.onReady(this.duration()); }
            else if (e.data === S.PAUSED || e.data === S.CUED) { this.playing = false; this.handlers.onState(false); }
            else if (e.data === S.ENDED) { this.playing = false; this.handlers.onState(false); this.handlers.onEnded(); }
            if (e.data === S.CUED) this.handlers.onReady(this.duration());
          },
        },
      });
    }).catch((err) => { this.host.setAttribute("data-error", String(err.message ?? err)); });
    this.timer = window.setInterval(() => {
      if (this.player && this.ready) this.handlers.onTime(this.currentTime());
    }, 250);
  }

  load(video: GraphVideo, start: number, autoplay: boolean) {
    if (!this.player || !this.ready) { this.pending = { videoId: video.id, start, autoplay }; return; }
    if (autoplay) this.player.loadVideoById({ videoId: video.id, startSeconds: start });
    else this.player.cueVideoById({ videoId: video.id, startSeconds: start });
    this.player.setPlaybackRate(this.rate);
  }

  play() { this.player?.playVideo(); }
  pause() { this.player?.pauseVideo(); }
  seek(s: number) { this.player?.seekTo(Math.max(0, s), true); this.handlers.onTime(s); }
  currentTime() { try { return this.player?.getCurrentTime() ?? 0; } catch { return 0; } }
  duration() { try { return this.player?.getDuration() ?? 0; } catch { return 0; } }
  setRate(rate: number) { this.rate = rate; this.player?.setPlaybackRate(rate); }
  isPlaying() { return this.playing; }
  destroy() {
    window.clearInterval(this.timer);
    try { this.player?.destroy(); } catch { /* the iframe is gone */ }
    this.host.innerHTML = "";
  }
}

/* ---------------- Local file ---------------- */

class FileAdapter implements PlayerAdapter {
  readonly kind = "file" as const;
  private el: HTMLVideoElement;
  private rate = 1;

  constructor(private host: HTMLElement, private handlers: PlayerHandlers) {
    this.el = document.createElement("video");
    this.el.playsInline = true;
    this.el.preload = "metadata";
    this.el.style.width = "100%";
    this.el.style.height = "100%";
    this.el.style.background = "#000";
    host.appendChild(this.el);
    this.el.addEventListener("timeupdate", () => handlers.onTime(this.el.currentTime));
    this.el.addEventListener("play", () => handlers.onState(true));
    this.el.addEventListener("pause", () => handlers.onState(false));
    this.el.addEventListener("ended", () => handlers.onEnded());
    this.el.addEventListener("loadedmetadata", () => handlers.onReady(this.el.duration));
  }

  load(video: GraphVideo, start: number, autoplay: boolean) {
    this.el.src = video.url || `/media/${video.id}.mp4`;
    this.el.currentTime = start;
    this.el.playbackRate = this.rate;
    if (autoplay) this.el.play().catch(() => { /* autoplay refused: the user presses play */ });
  }

  play() { this.el.play().catch(() => undefined); }
  pause() { this.el.pause(); }
  seek(s: number) { this.el.currentTime = Math.max(0, s); this.handlers.onTime(s); }
  currentTime() { return this.el.currentTime; }
  duration() { return isFinite(this.el.duration) ? this.el.duration : 0; }
  setRate(rate: number) { this.rate = rate; this.el.playbackRate = rate; }
  isPlaying() { return !this.el.paused && !this.el.ended; }
  destroy() { this.el.pause(); this.el.removeAttribute("src"); this.host.innerHTML = ""; }
}

export function createPlayer(host: HTMLElement, source: "youtube" | "file", handlers: PlayerHandlers): PlayerAdapter {
  return source === "file" ? new FileAdapter(host, handlers) : new YouTubeAdapter(host, handlers);
}
