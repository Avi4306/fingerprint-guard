import { useEffect, useRef, useState } from "react";
import type { DragEvent, ReactNode } from "react";
import { fetchBlobUrl } from "../services/api";

export function StatCard({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="card">
      <p className="text-sm text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-400">{hint}</p>}
    </div>
  );
}

type NoticeTone = "info" | "success" | "warning" | "error";

const TONES: Record<NoticeTone, string> = {
  info: "border-blue-200 bg-blue-50 text-blue-900",
  success: "border-emerald-200 bg-emerald-50 text-emerald-900",
  warning: "border-amber-200 bg-amber-50 text-amber-900",
  error: "border-red-200 bg-red-50 text-red-900",
};

export function Notice({ tone = "info", children }: { tone?: NoticeTone; children: ReactNode }) {
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`rounded-lg border px-4 py-3 text-sm ${TONES[tone]}`}>
      {children}
    </div>
  );
}

const VERDICT_STYLES: Record<string, { label: string; className: string }> = {
  exact_copy_match: { label: "Exact copy match", className: "bg-red-100 text-red-800" },
  confirmed_candidate: { label: "Confirmed candidate", className: "bg-red-100 text-red-800" },
  probable_source: { label: "Probable source", className: "bg-amber-100 text-amber-900" },
  collusion_suspected: { label: "Collusion suspected", className: "bg-purple-100 text-purple-800" },
  inconclusive: { label: "Inconclusive", className: "bg-slate-200 text-slate-700" },
  no_match: { label: "No match", className: "bg-emerald-100 text-emerald-800" },
};

export function VerdictBadge({ verdict }: { verdict: string }) {
  const style = VERDICT_STYLES[verdict] ?? { label: verdict, className: "bg-slate-100 text-slate-700" };
  return <span className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium ${style.className}`}>{style.label}</span>;
}

export function StatusBadge({ ok, okText, badText }: { ok: boolean; okText: string; badText: string }) {
  return (
    <span
      className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium ${
        ok ? "bg-emerald-100 text-emerald-800" : "bg-slate-200 text-slate-700"
      }`}
    >
      {ok ? okText : badText}
    </span>
  );
}

interface DropZoneProps {
  onFile: (file: File) => void;
  accept?: string;
  disabled?: boolean;
  label?: string;
}

export function DropZone({ onFile, accept = "image/png,image/jpeg,image/webp", disabled, label }: DropZoneProps) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files?.[0];
    if (file) onFile(file);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => !disabled && inputRef.current?.click()}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !disabled) inputRef.current?.click();
      }}
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
        dragging ? "border-brand-500 bg-brand-50" : "border-slate-300 bg-white hover:border-brand-500"
      } ${disabled ? "cursor-not-allowed opacity-50" : ""}`}
    >
      <p className="text-sm font-medium text-slate-700">{label ?? "Drop an image here, or click to choose"}</p>
      <p className="mt-1 text-xs text-slate-500">PNG, JPEG or WebP</p>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
    </div>
  );
}

// Loads an authenticated image through the API and shows it. The object URL is revoked on unmount.
export function AuthedImage({ path, alt, className }: { path: string; alt: string; className?: string }) {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let url: string | null = null;
    setFailed(false);
    fetchBlobUrl(path)
      .then((u) => {
        url = u;
        if (active) setSrc(u);
        else URL.revokeObjectURL(u);
      })
      .catch(() => active && setFailed(true));
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
      setSrc(null);
    };
  }, [path]);

  if (failed) return <div className={`flex items-center justify-center bg-slate-100 text-xs text-slate-500 ${className ?? ""}`}>Preview unavailable</div>;
  if (!src) return <div className={`animate-pulse bg-slate-200 ${className ?? ""}`} aria-label="Loading image" />;
  return <img src={src} alt={alt} className={className} />;
}
