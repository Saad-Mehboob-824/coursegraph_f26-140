// Number and time formats, as the prototype writes them.

/** minutes -> "45 min" or "2h 30m" */
export function mins(m: number): string {
  m = Math.round(m);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60), r = m % 60;
  return `${h}h` + (r ? ` ${r < 10 ? "0" : ""}${r}m` : "");
}

/** seconds -> "2h 30m", "12 min" or "40 s" for short spans */
export function duration(sec: number): string {
  if (sec < 90) return `${Math.max(0, Math.round(sec))} s`;
  return mins(sec / 60);
}

/** seconds -> "m:ss" or "h:mm:ss" */
export function clock(sec: number): string {
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return (h ? `${h}:` : "") + `${mm}:${String(s).padStart(2, "0")}`;
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}
