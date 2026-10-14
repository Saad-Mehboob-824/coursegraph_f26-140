// Small building blocks. They render the prototype's markup and class names, so the
// prototype's stylesheets (src/styles/) style them unchanged.
import { ReactNode, useEffect, useRef } from "react";

export function Icon({ name, bold, fill }: { name: string; bold?: boolean; fill?: boolean }) {
  const family = bold ? "ph-bold" : fill ? "ph-fill" : "ph";
  return <i className={`${family} ph-${name}`} aria-hidden="true" />;
}

export function BrandMark({ size = 22 }: { size?: number }) {
  return (
    <svg className="brand__mark" width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M12 4.6 5.4 8.4M12 4.6l6.6 3.8M5.4 8.4v7.2M18.6 8.4v7.2M5.4 15.6 12 19.4M18.6 15.6 12 19.4"
        stroke="#3f8c88" strokeWidth="1.2" />
      <circle cx="12" cy="4.6" r="2.5" fill="#63c7c0" />
      <circle cx="5.4" cy="15.6" r="2" fill="#7fa9e0" />
      <circle cx="18.6" cy="8.4" r="2" fill="#b58bd6" />
      <circle cx="12" cy="19.4" r="1.7" fill="#d9a441" />
      <circle cx="5.4" cy="8.4" r="1.5" fill="#3f8c88" />
      <circle cx="18.6" cy="15.6" r="1.5" fill="#3f8c88" />
    </svg>
  );
}

export type Tone = "ok" | "run" | "fail" | "idle";

export function Badge({ tone, icon, children, id }: { tone: Tone; icon?: string; children: ReactNode; id?: string }) {
  return (
    <span className={`badge badge--${tone}`} id={id}>
      {icon && <Icon name={icon} />}
      {children}
    </span>
  );
}

export function Notice({ tone, icon, title, children }: {
  tone: "info" | "warn" | "fail" | "ok"; icon: string; title: string; children?: ReactNode;
}) {
  return (
    <div className={`notice notice--${tone}`} style={{ marginBottom: "var(--s-6)" }} role={tone === "fail" ? "alert" : undefined}>
      <Icon name={icon} />
      <div>
        <strong>{title}</strong>
        {children && <p>{children}</p>}
      </div>
    </div>
  );
}

export function Metric({ value, label, id }: { value: ReactNode; label: string; id?: string }) {
  return (
    <div className="metric">
      <span className="metric-value" id={id}>{value}</span>
      <span className="metric-label">{label}</span>
    </div>
  );
}

/** A progress bar that is also a number. */
export function Bar({ pct, running }: { pct: number; running?: boolean }) {
  const p = Math.max(0, Math.min(100, pct));
  return (
    <div className="stage__prog">
      <div className="bar" role="progressbar" aria-valuenow={Math.round(p)} aria-valuemin={0} aria-valuemax={100}>
        <div className={`bar__fill${running ? " bar__fill--run" : ""}`} style={{ width: `${p.toFixed(0)}%` }} />
      </div>
      <span className="mono dim" style={{ fontSize: "var(--t-micro)" }}>{p.toFixed(0)}%</span>
    </div>
  );
}

/** The prototype's modal: a scrim, focus on the main action, Escape closes it. */
export function Dialog({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    ref.current?.querySelector<HTMLElement>("[data-autofocus]")?.focus();
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("keydown", esc);
      prev?.focus?.();
    };
  }, [onClose]);
  return (
    <div className="scrim" role="dialog" aria-modal="true" aria-labelledby="dlg-title"
      onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" ref={ref}>
        <h2 id="dlg-title" style={{ fontSize: "var(--t-h2)" }}>{title}</h2>
        {children}
      </div>
    </div>
  );
}
