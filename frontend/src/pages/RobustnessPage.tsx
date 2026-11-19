import { useEffect, useState } from "react";
import { useAuth } from "../auth/AuthContext";
import { Notice, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, apiGet, apiPost, apiPostBlob, apiUpload } from "../services/api";
import type { Attack, CollusionReport, FingerprintCopy, InvestigationDetail, RobustnessReport } from "../types";
import { fixed, percent } from "../utils/format";
import { InvestigationReport } from "./LeaksPage";

interface PreviewTarget {
  attackName: string;
  attackLabel: string;
  level: number;
  levelLabel: string;
}

export function RobustnessPage() {
  const { can } = useAuth();
  const copies = useAsync(() => apiGet<FingerprintCopy[]>("/fingerprints?limit=500"), []);
  const attacks = useAsync(() => apiGet<Attack[]>("/robustness/attacks"), []);

  if (copies.loading || attacks.loading) return <p className="text-sm text-slate-500">Loading…</p>;
  if (copies.error || attacks.error) return <Notice tone="error">{copies.error ?? attacks.error}</Notice>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Robustness testing</h1>
        <p className="text-sm text-slate-500">
          Apply common edits and measure fingerprint recovery. Preview a deterministic trial sample for any attack level, then run leak detection on that exact image. The payload is never displayed.
        </p>
      </div>
      <SingleCopyTest copies={copies.data ?? []} attacks={attacks.data ?? []} />
      {can("admin") && <CollusionTest copies={copies.data ?? []} />}
    </div>
  );
}

function SingleCopyTest({ copies, attacks }: { copies: FingerprintCopy[]; attacks: Attack[] }) {
  const [copyId, setCopyId] = useState("");
  const [selected, setSelected] = useState<Set<string>>(new Set(["jpeg", "crop", "blur"]));
  const [trials, setTrials] = useState(3);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<RobustnessReport | null>(null);
  const [previewTarget, setPreviewTarget] = useState<PreviewTarget | null>(null);
  const [error, setError] = useState<string | null>(null);

  const toggle = (name: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });

  const run = async () => {
    setBusy(true);
    setError(null);
    setReport(null);
    setPreviewTarget(null);
    try {
      setReport(
        await apiPost<RobustnessReport>("/robustness/test", {
          copy_id: copyId,
          attacks: [...selected],
          trials,
        }),
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The test could not be completed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card space-y-5">
      <h2 className="font-semibold">Test one copy</h2>
      <div className="grid gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <label className="label" htmlFor="copy-select">Fingerprinted copy</label>
          <select id="copy-select" className="input" value={copyId} onChange={(e) => setCopyId(e.target.value)}>
            <option value="">Choose a copy…</option>
            {copies.map((c) => (
              <option key={c.id} value={c.id}>
                {c.recipient_name} · {c.source_title}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="label" htmlFor="trials">Trials per level</label>
          <input
            id="trials"
            type="number"
            min={1}
            max={10}
            className="input"
            value={trials}
            onChange={(e) => setTrials(Math.min(10, Math.max(1, Number(e.target.value) || 1)))}
          />
        </div>
      </div>

      <fieldset>
        <legend className="label">Attacks</legend>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {attacks.map((a) => (
            <label key={a.name} className="flex cursor-pointer items-start gap-2 rounded-lg border border-slate-200 bg-white p-3 text-sm">
              <input
                type="checkbox"
                className="mt-0.5 accent-brand-600"
                checked={selected.has(a.name)}
                onChange={() => toggle(a.name)}
              />
              <span>
                <span className="block font-medium">{a.label}</span>
                <span className="block text-xs text-slate-500">{a.description}</span>
              </span>
            </label>
          ))}
        </div>
      </fieldset>

      <div className="flex items-center gap-3">
        <button type="button" className="btn-primary" disabled={!copyId || selected.size === 0 || busy} onClick={run}>
          {busy ? "Running…" : "Run robustness test"}
        </button>
        {busy && <span className="text-sm text-slate-500">This can take a little while.</span>}
      </div>
      {error && <Notice tone="error">{error}</Notice>}

      {report && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            <StatusBadge ok={report.baseline_detected} okText="Clean copy detected" badText="Clean copy not detected" />
            <StatusBadge ok={!report.false_positive} okText="No false positive on original" badText="False positive on original" />
            <span className="text-xs text-slate-500 self-center">
              Overall recovery {percent(report.overall_recovery_rate)} · mean BER {fixed(report.mean_ber, 3)} · engine {report.engine}
            </span>
          </div>
          {report.attacks.map((attack) => (
            <div key={attack.name} className="overflow-x-auto rounded-lg border border-slate-200">
              <div className="flex items-center justify-between bg-slate-50 px-3 py-2">
                <h3 className="text-sm font-semibold">{attack.label}</h3>
                {!attack.geometry_preserved && (
                  <span className="text-xs text-amber-700">Changes dimensions: spread engine may not recover</span>
                )}
              </div>
              <table className="min-w-full divide-y divide-slate-100">
                <thead>
                  <tr>
                    <th className="th">Level</th>
                    <th className="th">Recovery</th>
                    <th className="th">Detection</th>
                    <th className="th">Mean BER</th>
                    <th className="th">PSNR (dB)</th>
                    <th className="th">Errors</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {attack.levels.map((lv) => (
                    <tr key={lv.level}>
                      <td className="td">
                        <div className="flex items-center gap-2">
                          <span>{lv.label}</span>
                          <button
                            type="button"
                            className="btn-secondary px-2 py-1 text-xs"
                            onClick={() => setPreviewTarget({
                              attackName: attack.name,
                              attackLabel: attack.label,
                              level: lv.level,
                              levelLabel: lv.label,
                            })}
                          >
                            Preview
                          </button>
                        </div>
                      </td>
                      <td className="td tabular-nums">{percent(lv.recovery_rate)}</td>
                      <td className="td tabular-nums">{percent(lv.detection_rate)}</td>
                      <td className="td tabular-nums">{fixed(lv.mean_ber, 3)}</td>
                      <td className="td tabular-nums">{fixed(lv.mean_psnr_db, 1)}</td>
                      <td className="td tabular-nums">{lv.errors}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
          {previewTarget && (
            <AttackPreview copyId={copyId} target={previewTarget} onClose={() => setPreviewTarget(null)} />
          )}
        </div>
      )}
    </section>
  );
}

function AttackPreview({
  copyId,
  target,
  onClose,
}: {
  copyId: string;
  target: PreviewTarget;
  onClose: () => void;
}) {
  const [previewBlob, setPreviewBlob] = useState<Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [investigating, setInvestigating] = useState(false);
  const [detail, setDetail] = useState<InvestigationDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let objectUrl: string | null = null;
    setLoading(true);
    setError(null);
    setDetail(null);
    setPreviewBlob(null);
    setPreviewUrl(null);

    void apiPostBlob("/robustness/preview", {
      copy_id: copyId,
      attack: target.attackName,
      level: target.level,
      seed: 0,
    }).then((blob) => {
      if (cancelled) return;
      objectUrl = URL.createObjectURL(blob);
      setPreviewBlob(blob);
      setPreviewUrl(objectUrl);
    }).catch((err) => {
      if (!cancelled) setError(err instanceof ApiError ? err.message : "Could not create the attack preview.");
    }).finally(() => {
      if (!cancelled) setLoading(false);
    });

    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [copyId, target.attackName, target.level]);

  const investigate = async () => {
    if (!previewBlob) return;
    setInvestigating(true);
    setError(null);
    setDetail(null);
    try {
      const form = new FormData();
      form.append("file", previewBlob, `${target.attackName}-${target.level}.png`);
      setDetail(await apiUpload<InvestigationDetail>("/leaks/detect", form));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Leak detection could not analyze this attack sample.");
    } finally {
      setInvestigating(false);
    }
  };

  return (
    <section className="card space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="font-semibold">{target.attackLabel} · {target.levelLabel}</h3>
          <p className="text-xs text-slate-500">Trial 1 sample. Leak detection below analyzes this exact PNG.</p>
        </div>
        <button type="button" className="btn-secondary px-3 py-1 text-xs" onClick={onClose}>Close</button>
      </div>
      {loading && <p className="text-sm text-slate-500">Creating preview…</p>}
      {error && <Notice tone="error">{error}</Notice>}
      {previewUrl && (
        <div className="space-y-3">
          <img
            src={previewUrl}
            alt={`${target.attackLabel} attack result at ${target.levelLabel}`}
            className="max-h-[32rem] max-w-full rounded-lg border border-slate-200 object-contain"
          />
          <button type="button" className="btn-primary" disabled={investigating} onClick={() => void investigate()}>
            {investigating ? "Running leak detection…" : "Run leak detection on this image"}
          </button>
        </div>
      )}
      {detail && <InvestigationReport detail={detail} />}
    </section>
  );
}

function CollusionTest({ copies }: { copies: FingerprintCopy[] }) {
  const [chosen, setChosen] = useState<string[]>([]);
  const [mode, setMode] = useState<"average" | "random">("average");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<CollusionReport | null>(null);
  const [investigation, setInvestigation] = useState<InvestigationDetail | null>(null);
  const [investigating, setInvestigating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const previewToBlob = (dataUrl: string): Blob => {
    const [header, encoded] = dataUrl.split(",", 2);
    const mime = /^data:(.*?);base64$/.exec(header)?.[1] ?? "image/png";
    if (!encoded) throw new Error("The combined image preview is empty.");
    const binary = atob(encoded);
    const chunks: ArrayBuffer[] = [];
    for (let offset = 0; offset < binary.length; offset += 64 * 1024) {
      const end = Math.min(offset + 64 * 1024, binary.length);
      const chunk = new Uint8Array(end - offset);
      for (let i = offset; i < end; i += 1) chunk[i - offset] = binary.charCodeAt(i);
      chunks.push(chunk.buffer as ArrayBuffer);
    }
    return new Blob(chunks, { type: mime });
  };

  // Collusion only makes sense for copies of the same source image.
  const sourceId = chosen.length > 0 ? copies.find((c) => c.id === chosen[0])?.source_id : undefined;
  const eligible = copies.filter((c) => !sourceId || c.source_id === sourceId);

  const toggle = (id: string) => {
    setReport(null);
    setInvestigation(null);
    setChosen((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 5 ? [...prev, id] : prev));
  };

  const run = async () => {
    setBusy(true);
    setError(null);
    setReport(null);
    setInvestigation(null);
    try {
      setReport(await apiPost<CollusionReport>("/robustness/collusion", { copy_ids: chosen, mode }));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The collusion test could not be completed.");
    } finally {
      setBusy(false);
    }
  };

  const investigateCombined = async () => {
    if (!report?.preview_data_url) return;
    setInvestigating(true);
    setError(null);
    setInvestigation(null);
    try {
      const blob = previewToBlob(report.preview_data_url);
      const form = new FormData();
      form.append("file", blob, "collusion-simulation.png");
      setInvestigation(await apiUpload<InvestigationDetail>("/leaks/detect", form));
    } catch (err) {
      setError(err instanceof Error ? err.message : `Leak detection failed: ${String(err)}`);
    } finally {
      setInvestigating(false);
    }
  };

  return (
    <section className="card space-y-4">
      <div>
        <h2 className="font-semibold">Collusion simulation (administrators)</h2>
        <p className="text-sm text-slate-500">
          Combine two to five copies of the same source, as colluding leakers might, and see which fingerprints remain
          detectable. The result is a simulation, not an accusation.
        </p>
      </div>
      <fieldset>
        <legend className="label">Copies (2–5, same source)</legend>
        <div className="grid gap-2 sm:grid-cols-2">
          {eligible.map((c) => (
            <label key={c.id} className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm">
              <input type="checkbox" className="accent-brand-600" checked={chosen.includes(c.id)} onChange={() => toggle(c.id)} />
              <span className="truncate">{c.recipient_name} · {c.source_title}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label className="label" htmlFor="collusion-mode">Combination method</label>
          <select id="collusion-mode" className="input" value={mode} onChange={(e) => setMode(e.target.value as "average" | "random")}>
            <option value="average">Average pixels</option>
            <option value="random">Random pixel choice</option>
          </select>
        </div>
        <button type="button" className="btn-primary" disabled={chosen.length < 2 || busy} onClick={run}>
          {busy ? "Simulating…" : "Run simulation"}
        </button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {report && (
        <div className="space-y-3">
          <Notice tone="warning">{report.note}</Notice>
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">Combined image preview</h3>
            <img
              src={report.preview_data_url}
              alt="Image produced by the collusion simulation"
              className="max-h-[32rem] max-w-full rounded-lg border border-slate-200 object-contain"
            />
            <button type="button" className="btn-primary" disabled={investigating} onClick={() => void investigateCombined()}>
              {investigating ? "Running leak detection…" : "Run leak detection on combined image"}
            </button>
          </div>
          <p className="text-sm">
            Detected {report.detected_count} of {report.colluder_count} colluding fingerprints.
          </p>
          <ul className="divide-y divide-slate-100 rounded-lg border border-slate-200">
            {report.results.map((r) => (
              <li key={r.copy_id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm">
                <span className="font-mono text-xs">{r.recipient_reference}</span>
                <span className="tabular-nums text-slate-600">BER {fixed(r.ber, 3)} · confidence {fixed(r.confidence, 2)}</span>
                <StatusBadge ok={r.detected} okText="Still detectable" badText="Not detected" />
              </li>
            ))}
          </ul>
          {investigation && <InvestigationReport detail={investigation} />}
        </div>
      )}
    </section>
  );
}
