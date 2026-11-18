import { useEffect, useState } from "react";
import { DropZone, Notice, VerdictBadge } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, apiGet, apiUpload, downloadBlob, fetchBlobUrl } from "../services/api";
import type { InvestigationDetail, InvestigationSummary } from "../types";
import { fixed, formatDate, percent } from "../utils/format";

interface SourceRow {
  source_title?: string;
  outcome?: string;
  confidence?: number;
  margin?: number | null;
  effective_bits?: number;
  ranked?: {
    recipient_name?: string;
    recipient_reference?: string;
    matched_bits: number;
    total_bits: number;
    bra: number;
    p_value: number;
  }[];
}

const FALLBACK_DISCLAIMER =
  "Detection confidence is evidence, not proof of identity or wrongdoing. Confirm independently before taking any action against anyone.";

const REPORT_SECTIONS = [
  ["overview", "Investigation metadata and verdict"],
  ["visual_comparison", "Visual comparison and pixel-change maps"],
  ["supporting_evidence", "Supporting evidence and findings"],
  ["watermark_statistics", "Watermark statistics and rankings"],
  ["matching", "Pixel, SIFT and ResNet matching"],
  ["modifications", "Modifications and visualizations"],
  ["cryptography", "Cryptographic verification"],
  ["metadata_forensics", "Metadata, ELA and EXIF"],
  ["confidence_limitations", "Confidence and limitations"],
  ["next_steps", "Recommended next steps"],
] as const;

export function LeaksPage() {
  const list = useAsync(() => apiGet<InvestigationSummary[]>("/investigations"), []);
  const [detail, setDetail] = useState<InvestigationDetail | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  const open = async (id: string) => {
    setDetailError(null);
    try {
      setDetail(await apiGet<InvestigationDetail>(`/investigations/${id}`));
    } catch (err) {
      setDetailError(err instanceof ApiError ? err.message : "Could not load the investigation.");
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Leak investigations</h1>
        <p className="text-sm text-slate-500">
          Upload a suspected leaked image. Verdicts are evidence for human review. Nobody is named unless one
          match is confident and clearly separated from the rest.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-1">
          <NewInvestigation onCreated={(d) => { setDetail(d); list.reload(); }} />
          <section className="card">
            <h2 className="font-semibold">History</h2>
            {list.loading && <p className="mt-2 text-sm text-slate-500">Loading…</p>}
            {list.error && <Notice tone="error">{list.error}</Notice>}
            {list.data?.length === 0 && <p className="mt-2 text-sm text-slate-500">No investigations yet.</p>}
            <ul className="mt-3 divide-y divide-slate-100">
              {list.data?.map((row) => (
                <li key={row.id}>
                  <button type="button" onClick={() => open(row.id)} className="w-full py-2 text-left hover:bg-slate-50">
                    <span className="flex items-center justify-between gap-2">
                      <span className="truncate text-sm font-medium">{row.filename}</span>
                      <VerdictBadge verdict={row.verdict} />
                    </span>
                    <span className="block text-xs text-slate-500">{formatDate(row.created_at)}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>

        <div className="lg:col-span-2">
          {detailError && <Notice tone="error">{detailError}</Notice>}
          {detail ? (
            <div className="space-y-4">
              <ReportDownload key={detail.id} investigationId={detail.id} />
              <InvestigationReport detail={detail} />
            </div>
          ) : (
            <section className="card text-sm text-slate-500">Run an investigation or pick one from the history.</section>
          )}
        </div>
      </div>
    </div>
  );
}

function ReportDownload({ investigationId }: { investigationId: string }) {
  const [detail, setDetail] = useState<"detailed" | "concise">("detailed");
  const [selected, setSelected] = useState<Set<string>>(
    () => new Set(REPORT_SECTIONS.map(([key]) => key)),
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggle = (name: string) => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  const download = async () => {
    setBusy(true);
    setError(null);
    const query = new URLSearchParams({ detail });
    selected.forEach((section) => query.append("sections", section));
    try {
      await downloadBlob(
        `/investigations/${encodeURIComponent(investigationId)}/report?${query.toString()}`,
        `investigation-${investigationId}.pdf`,
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The PDF report could not be generated.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card space-y-3">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="font-semibold">Investigation PDF report</h2>
          <p className="text-xs text-slate-500">Unavailable evidence is identified rather than inferred.</p>
        </div>
        <div className="flex items-end gap-3">
          <div>
            <label className="label" htmlFor="report-detail">Report detail</label>
            <select id="report-detail" className="input" value={detail} onChange={(event) => setDetail(event.target.value as "detailed" | "concise")}>
              <option value="detailed">Complete detailed report</option>
              <option value="concise">Concise report</option>
            </select>
          </div>
          <button type="button" className="btn-primary" disabled={busy || selected.size === 0} onClick={download}>
            {busy ? "Generating…" : "Download PDF"}
          </button>
        </div>
      </div>
      <fieldset>
        <legend className="label">Sections to include</legend>
        <div className="grid gap-2 sm:grid-cols-2">
          {REPORT_SECTIONS.map(([key, label]) => (
            <label key={key} className="flex items-start gap-2 text-sm text-slate-700">
              <input type="checkbox" className="mt-1 accent-brand-600" checked={selected.has(key)} onChange={() => toggle(key)} />
              <span>{label}</span>
            </label>
          ))}
        </div>
      </fieldset>
      {selected.size === 0 && <p className="text-xs text-amber-700">Select at least one section.</p>}
      {error && <Notice tone="error">{error}</Notice>}
    </section>
  );
}

function NewInvestigation({ onCreated }: { onCreated: (d: InvestigationDetail) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      onCreated(await apiUpload<InvestigationDetail>("/leaks/detect", form));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The investigation failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card space-y-3">
      <h2 className="font-semibold">New investigation</h2>
      <DropZone onFile={run} disabled={busy} label={busy ? "Analysing…" : undefined} />
      {error && <Notice tone="error">{error}</Notice>}
    </section>
  );
}
function VisualEvidenceGallery({ detail }: { detail: InvestigationDetail }) {
  const evidence = detail.result.visual_evidence;
  const [images, setImages] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const urls: string[] = [];

    setImages({});
    setError(null);

    if (!evidence || evidence.status !== "completed") {
      return () => {};
    }

    const loadImages = async () => {
      const loaded: Record<string, string> = {};

      for (const name of Object.keys(evidence.images ?? {})) {
        try {
          const url = await fetchBlobUrl(
            `/investigations/${detail.id}/visuals/${encodeURIComponent(name)}`
          );

          urls.push(url);
          loaded[name] = url;
        } catch {
          if (!cancelled) {
            setError("Some visual evidence could not be loaded.");
          }
        }
      }

      if (!cancelled) {
        setImages(loaded);
      }
    };

    void loadImages();

    return () => {
      cancelled = true;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [detail.id, evidence]);

  if (!evidence) return null;

  return (
    <section className="card space-y-3">
      <h2 className="font-semibold">Visual evidence</h2>

      {evidence.status !== "completed" && (
        <p className="text-sm text-slate-500">
          Visual evidence: {evidence.status}
          {evidence.reason ? ` — ${evidence.reason}` : ""}
        </p>
      )}

      {error && <Notice tone="error">{error}</Notice>}

      <div className="grid gap-4 sm:grid-cols-2">
        {Object.entries(images).map(([name, url]) => (
          <div key={name} className="space-y-2">
            <h3 className="text-sm font-medium capitalize">
              {name.replace(/_/g, " ")}
            </h3>
            <a href={url} target="_blank" rel="noreferrer">
              <img
                src={url}
                alt={`Investigation visual: ${name}`}
                className="w-full rounded-lg border border-slate-200"
                loading="lazy"
              />
            </a>
          </div>
        ))}
      </div>

      {evidence.status === "completed" && Object.keys(images).length === 0 && !error && (
        <p className="text-sm text-slate-500">Loading visual evidence…</p>
      )}
    </section>
  );
}
function InvestigationReport({ detail }: { detail: InvestigationDetail }) {
  const sources = (detail.result.sources ?? []) as SourceRow[];
  const disclaimer = typeof detail.result.disclaimer === "string" ? detail.result.disclaimer : FALLBACK_DISCLAIMER;
  const reason = typeof detail.result.reason === "string" ? detail.result.reason : null;
  const decisionReasons = Array.isArray(detail.result.reasons)
    ? detail.result.reasons.filter((item): item is string => typeof item === "string")
    : [];
  const matchedCopy = detail.result.matched_copy;
  const visualMatches = detail.result.ai_visual_retrieval;
  const methodMatches = visualMatches?.methods ?? (
    visualMatches?.matches && visualMatches.primary_method
      ? { [visualMatches.primary_method]: visualMatches.matches }
      : {}
  );
  const methodOrder = ["pixel", "sift", "resnet"].filter((method) => method in methodMatches);

  return (
    <div className="space-y-4">
      <section className="card space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-wide text-slate-500">Verdict</p>
            <div className="mt-1"><VerdictBadge verdict={detail.verdict} /></div>
          </div>
          <div className="text-right text-sm">
            <p>Evidence score <span className="font-semibold tabular-nums">{percent(detail.confidence)}</span></p>
            <p className="text-xs text-slate-500">A system evidence score, not a calibrated probability.</p>
            <p className="text-xs text-slate-500">{detail.sources_evaluated} source(s) evaluated · {detail.engine}</p>
          </div>
        </div>
        {reason && <p className="text-sm text-slate-700">{reason}</p>}
        {decisionReasons.length > 0 && (
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
            {decisionReasons.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}
          </ul>
        )}
        {matchedCopy && (detail.verdict === "exact_copy_match" || detail.verdict === "probable_source") && (
          <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
            <h2 className="text-sm font-semibold text-emerald-950">Matched copy details</h2>
            <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-2">
              <div><dt className="text-xs text-slate-500">Recipient</dt><dd className="font-medium">{matchedCopy.recipient_name}</dd></div>
              <div><dt className="text-xs text-slate-500">Recipient reference</dt><dd>{matchedCopy.recipient_reference}</dd></div>
              <div><dt className="text-xs text-slate-500">Source image</dt><dd>{matchedCopy.source_title}</dd></div>
              <div><dt className="text-xs text-slate-500">Fingerprint scheme</dt><dd>{matchedCopy.scheme}</dd></div>
              <div><dt className="text-xs text-slate-500">Copy created</dt><dd>{formatDate(matchedCopy.created_at)}</dd></div>
              <div><dt className="text-xs text-slate-500">Copy ID</dt><dd className="break-all font-mono text-xs">{matchedCopy.copy_id}</dd></div>
            </dl>
          </div>
        )}
        {detail.copy_id && (
          <p className="text-sm">
            Matched copy: <span className="font-mono text-xs">{detail.copy_id}</span>
          </p>
        )}
        <Notice tone="warning">{disclaimer}</Notice>
        <dl className="grid grid-cols-2 gap-2 text-xs text-slate-500 sm:grid-cols-4">
          <div><dt>File</dt><dd className="truncate text-slate-700">{detail.filename}</dd></div>
          <div><dt>Size</dt><dd className="text-slate-700">{detail.width}×{detail.height}</dd></div>
          <div><dt>Run by</dt><dd className="text-slate-700">{detail.created_by ?? "—"}</dd></div>
          <div><dt>Recorded</dt><dd className="text-slate-700">{formatDate(detail.created_at)}</dd></div>
          <div className="col-span-2 sm:col-span-4"><dt>File SHA-256</dt><dd className="break-all font-mono text-slate-700">{detail.file_sha256}</dd></div>
        </dl>
      </section>
      <VisualEvidenceGallery detail={detail} />
      {visualMatches && (
        <section className="card space-y-3">
          <div>
            <h2 className="font-semibold">Visual source candidates</h2>
            <p className="text-xs text-slate-500">
              Pixel and SIFT/RANSAC matching run alongside {visualMatches.model ?? "optional ResNet matching"}.
              Scores are similarity measures, not probabilities; each method uses its own threshold.
            </p>
          </div>
          {methodOrder.length ? (
            <div className="space-y-3">
              {methodOrder.map((method) => {
                const matches = methodMatches[method] ?? [];
                const threshold = visualMatches.thresholds?.[method];
                const calibrated = visualMatches.threshold_calibrated?.[method] === true;
                return (
                  <div key={method} className="rounded-lg border border-slate-200 p-3">
                    <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
                      <h3 className="text-sm font-medium">{method.toUpperCase()}</h3>
                      <p className="text-xs text-slate-500">
                        {visualMatches.score_types?.[method] ?? "Similarity score"}
                        {threshold !== undefined && ` · threshold ${method === "sift" ? `${threshold} inliers` : fixed(threshold, 3)}${calibrated ? "" : " (uncalibrated)"}`}
                      </p>
                    </div>
                    {matches.length ? (
                      <ol className="divide-y divide-slate-100">
                        {matches.map((match, index) => (
                          <li key={match.source_id} className="flex items-center justify-between gap-3 py-2 text-sm">
                            <span><span className="mr-2 text-xs text-slate-400">#{index + 1}</span>{match.source_title}</span>
                            <span className="flex shrink-0 items-center gap-3 text-xs">
                              <span className="tabular-nums text-slate-600">{fixed(match.similarity, 3)}</span>
                              {method === "sift" && match.inliers !== undefined && (
                                <span className="text-slate-500">{match.inliers} RANSAC inliers</span>
                              )}
                              <span className={match.selected ? "text-emerald-700" : "text-slate-400"}>
                                {match.selected ? "Fingerprint checked" : "Below threshold"}
                              </span>
                            </span>
                          </li>
                        ))}
                      </ol>
                    ) : (
                      <p className="text-xs text-slate-500">No candidates were ranked by this method.</p>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              {visualMatches.reason ?? "No visual candidates were available."}
            </p>
          )}
          {visualMatches.errors && Object.entries(visualMatches.errors).length > 0 && (
            <ul className="list-disc space-y-1 pl-5 text-xs text-amber-800">
              {Object.entries(visualMatches.errors).map(([method, message]) => (
                <li key={method}>{method}: {message}</li>
              ))}
            </ul>
          )}
          {visualMatches.note && <p className="text-xs text-slate-500">{visualMatches.note}</p>}
        </section>
      )}
      {sources.length > 0 && (

        <section className="card overflow-x-auto">
          <h2 className="font-semibold">Evidence per source image</h2>
          <table className="mt-3 min-w-full divide-y divide-slate-100">
            <thead>
              <tr>
                <th className="th">Source</th>
                <th className="th">Outcome</th>
                <th className="th">Bit recovery accuracy</th>
                <th className="th">Margin</th>
                <th className="th">Recipient fingerprint rankings</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sources.map((s, i) => (
                <tr key={`${s.source_title ?? "src"}-${i}`}>
                  <td className="td">{s.source_title ?? "—"}</td>
                  <td className="td font-mono text-xs">{s.outcome ?? "—"}</td>
                  <td className="td tabular-nums">{s.confidence === undefined ? "—" : percent(s.confidence)}</td>
                  <td className="td tabular-nums">{fixed(s.margin, 2)}</td>
                  <td className="td">
                    {s.ranked?.length ? (
                      <ol className="space-y-1">
                        {s.ranked.slice(0, 3).map((rank, rankIndex) => (
                          <li key={`${rank.recipient_reference ?? rank.recipient_name ?? "recipient"}-${rankIndex}`}>
                            <span className="font-medium">{rank.recipient_name ?? rank.recipient_reference ?? "Unavailable"}</span>
                            <span className="ml-2 text-xs text-slate-500">
                              {rank.matched_bits}/{rank.total_bits} bits · {fixed(rank.bra, 1)}% BRA · p={rank.p_value.toExponential(2)}
                            </span>
                          </li>
                        ))}
                      </ol>
                    ) : (
                      <span className="text-slate-500">No recipient ranking retained</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
