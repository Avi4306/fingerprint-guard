import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { AuthedImage, DropZone, Notice, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { apiGet, apiPost, apiUpload, downloadBlob, fetchBlobUrl, ApiError } from "../services/api";
import type { EmbedResponse, FingerprintCopy, ImageRecord, Recipient } from "../types";
import { formatBytes, formatDate, fixed } from "../utils/format";

export function UploadPage() {
  const images = useAsync(() => apiGet<ImageRecord[]>("/images"), []);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedId && images.data && images.data.length > 0) setSelectedId(images.data[0].id);
  }, [images.data, selectedId]);

  const selected = images.data?.find((img) => img.id === selectedId) ?? null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Source images & distribution</h1>
        <p className="text-sm text-slate-500">
          Upload a master image, then create a unique fingerprinted copy for each recipient.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-1">
          <UploadForm onUploaded={(img) => { images.reload(); setSelectedId(img.id); }} />
          <section className="card">
            <h2 className="font-semibold">Source images</h2>
            {images.loading && <p className="mt-2 text-sm text-slate-500">Loading…</p>}
            {images.error && <Notice tone="error">{images.error}</Notice>}
            {images.data?.length === 0 && <p className="mt-2 text-sm text-slate-500">No images yet.</p>}
            <ul className="mt-3 space-y-1">
              {images.data?.map((img) => (
                <li key={img.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedId(img.id)}
                    className={`w-full rounded-lg px-3 py-2 text-left text-sm ${
                      img.id === selectedId ? "bg-brand-50 text-brand-700" : "hover:bg-slate-100"
                    }`}
                  >
                    <span className="block font-medium">{img.title}</span>
                    <span className="block text-xs text-slate-500">
                      {img.width}×{img.height} · {formatBytes(img.size_bytes)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>

        <div className="space-y-6 lg:col-span-2">
          {selected ? (
            <SourceDetail image={selected} />
          ) : (
            <section className="card text-sm text-slate-500">Select or upload a source image to begin.</section>
          )}
        </div>
      </div>
    </div>
  );
}

function UploadForm({ onUploaded }: { onUploaded: (img: ImageRecord) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [tags, setTags] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("title", title.trim());
      form.append("tags", tags);
      const created = await apiUpload<ImageRecord>("/images/upload", form);
      setFile(null);
      setTitle("");
      setTags("");
      onUploaded(created);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="card space-y-4">
      <h2 className="font-semibold">Upload a source image</h2>
      <DropZone onFile={setFile} disabled={busy} label={file ? file.name : undefined} />
      <div>
        <label className="label" htmlFor="img-title">Title</label>
        <input id="img-title" className="input" required maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />
      </div>
      <div>
        <label className="label" htmlFor="img-tags">Tags (comma separated)</label>
        <input id="img-tags" className="input" maxLength={500} value={tags} onChange={(e) => setTags(e.target.value)} />
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      <button type="submit" className="btn-primary w-full" disabled={!file || !title.trim() || busy}>
        {busy ? "Uploading…" : "Upload"}
      </button>
    </form>
  );
}

function SourceDetail({ image }: { image: ImageRecord }) {
  const recipients = useAsync(() => apiGet<Recipient[]>("/recipients"), []);
  const copies = useAsync(() => apiGet<FingerprintCopy[]>(`/fingerprints?source_id=${image.id}`), [image.id]);
  const [visualCopyId, setVisualCopyId] = useState<string | null>(null);

  return (
    <>
      <section className="card">
        <div className="flex flex-col gap-4 sm:flex-row">
          <AuthedImage
            path={`/images/${image.id}/file`}
            alt={image.title}
            className="h-40 w-full rounded-lg object-contain bg-slate-100 sm:w-56"
          />
          <div className="min-w-0 space-y-1 text-sm">
            <h2 className="text-lg font-semibold">{image.title}</h2>
            {image.description && <p className="text-slate-600">{image.description}</p>}
            <p className="text-slate-500">
              {image.width}×{image.height} · {formatBytes(image.size_bytes)} · {image.original_filename}
            </p>
            <p className="break-all font-mono text-xs text-slate-400">SHA-256 {image.sha256}</p>
          </div>
        </div>
      </section>

      <DistributePanel
        sourceId={image.id}
        recipients={recipients.data ?? []}
        copies={copies.data ?? []}
        loadingRecipients={recipients.loading}
        onDone={() => copies.reload()}
      />

      <section className="card">
        <h2 className="font-semibold">Fingerprinted copies</h2>
        {copies.error && <Notice tone="error">{copies.error}</Notice>}
        {copies.data && copies.data.length === 0 && (
          <p className="mt-2 text-sm text-slate-500">No copies have been created from this image yet.</p>
        )}
        {copies.data && copies.data.length > 0 && (
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200">
              <thead>
                <tr>
                  <th className="th">Recipient</th>
                  <th className="th">Reference</th>
                  <th className="th">Scheme</th>
                  <th className="th">PSNR (dB)</th>
                  <th className="th">Created</th>
                  <th className="th"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {copies.data.map((copy) => (
                  <tr key={copy.id}>
                    <td className="td font-medium">{copy.recipient_name}</td>
                    <td className="td font-mono text-xs">{copy.recipient_reference}</td>
                    <td className="td">
                      <StatusBadge
                        ok={copy.scheme === "dct-qim-v3" || copy.scheme === "rs"}
                        okText={copy.scheme === "rs" ? "RS" : "DCT-QIM"}
                        badText={copy.scheme}
                      />
                    </td>
                    <td className="td tabular-nums">{fixed(copy.psnr_db, 1)}</td>
                    <td className="td text-xs">{formatDate(copy.created_at)}</td>
                    <td className="td text-right">
                      <div className="flex flex-col items-end gap-2">
                        <DownloadCopy copy={copy} />
                        <button
                          type="button"
                          className="text-xs text-brand-700 underline"
                          onClick={() => setVisualCopyId((current) => current === copy.id ? null : copy.id)}
                        >
                          {visualCopyId === copy.id ? "Hide pixel changes" : "View pixel changes"}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {visualCopyId && copies.data && (
          <EmbeddingVisualization
            copy={copies.data.find((copy) => copy.id === visualCopyId) ?? null}
          />
        )}
      </section>
    </>
  );
}

function EmbeddingVisualization({ copy }: { copy: FingerprintCopy | null }) {
  const [images, setImages] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const urls: string[] = [];
    setImages({});
    setError(null);
    if (!copy) return () => {};

    const load = async () => {
      const loaded: Record<string, string> = {};
      for (const [name, path] of Object.entries(copy.embedding_visuals.images)) {
        try {
          const url = await fetchBlobUrl(path);
          urls.push(url);
          loaded[name] = url;
        } catch {
          if (!cancelled) setError("Some embedding visualization images could not be loaded.");
        }
      }
      if (!cancelled) setImages(loaded);
    };
    void load();
    return () => {
      cancelled = true;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [copy]);

  if (!copy) return null;

  const labels: Record<string, string> = {
    original: "Original image",
    watermarked: "Watermarked copy",
    pixel_change_mask: "Pixel-change mask (white = change > 1 level)",
    pixel_difference_intensity: "Grayscale difference intensity",
    pixel_difference_amplified: `Amplified difference (×${copy.embedding_visuals.amplification})`,
  };

  return (
    <div className="mt-4 space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-4">
      <div>
        <h3 className="font-semibold">Watermark embedding visualization</h3>
        <p className="text-xs text-slate-600">
          The binary mask uses a per-pixel maximum-channel threshold greater than {copy.embedding_visuals.threshold}
          {" "}intensity level. The grayscale maps show the actual spatial pixel differences; they do not expose DCT
          coefficients or mean each changed pixel independently carries a watermark bit.
        </p>
        <p className="mt-1 text-xs text-slate-500">{copy.embedding_visuals.note}</p>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      <div className="grid gap-4 sm:grid-cols-2">
        {Object.entries(images).map(([name, url]) => (
          <div key={name} className="space-y-1">
            <h4 className="text-sm font-medium">{labels[name] ?? name}</h4>
            <img src={url} alt={labels[name] ?? name} className="w-full rounded border border-slate-200" loading="lazy" />
          </div>
        ))}
      </div>
      {Object.keys(images).length === 0 && !error && (
        <p className="text-sm text-slate-500">Loading pixel-change visualizations…</p>
      )}
    </div>
  );
}

function DownloadCopy({ copy }: { copy: FingerprintCopy }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  return (
    <div className="inline-flex flex-col items-end gap-1">
      <button
        type="button"
        className="btn-secondary px-3 py-1 text-xs"
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          setError(null);
          try {
            await downloadBlob(`/fingerprints/${copy.id}/file`, `${copy.recipient_reference}.png`);
          } catch {
            setError("Download failed");
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? "Downloading…" : "Download"}
      </button>
      {error && <span className="text-xs text-red-700">{error}</span>}
    </div>
  );
}

function DistributePanel({
  sourceId,
  recipients,
  copies,
  loadingRecipients,
  onDone,
}: {
  sourceId: string;
  recipients: Recipient[];
  copies: FingerprintCopy[];
  loadingRecipients: boolean;
  onDone: () => void;
}) {
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<EmbedResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const legacyRecipientIds = new Set(
    copies.filter((copy) => copy.scheme !== "dct-qim-v3").map((copy) => copy.recipient_id),
  );

  const toggle = (id: string) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const distribute = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await apiPost<EmbedResponse>("/fingerprints/embed", {
        source_id: sourceId,
        recipient_ids: [...picked],
      });
      setResult(res);
      setPicked(new Set());
      onDone();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Distribution failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card space-y-4">
      <div>
        <h2 className="font-semibold">Create copies for recipients</h2>
        <p className="text-sm text-slate-500">
          Each recipient gets a unique fingerprinted copy. Select recipients with a legacy copy to replace it with the current DCT-QIM format, then download and redistribute the new file. Previously downloaded legacy files remain unchanged.
        </p>
      </div>
      {loadingRecipients && <p className="text-sm text-slate-500">Loading recipients…</p>}
      {!loadingRecipients && recipients.length === 0 && (
        <p className="text-sm text-slate-500">Add recipients on the Recipients page first.</p>
      )}
      {recipients.length > 0 && (
        <ul className="grid gap-2 sm:grid-cols-2">
          {recipients.map((r) => (
            <li key={r.id}>
              <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm hover:bg-slate-50">
                <input
                  type="checkbox"
                  checked={picked.has(r.id)}
                  onChange={() => toggle(r.id)}
                  className="h-4 w-4 accent-brand-600"
                />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium">{r.display_name}</span>
                  <span className="block truncate font-mono text-xs text-slate-400">{r.reference}</span>
                  {legacyRecipientIds.has(r.id) && (
                    <span className="block text-xs font-medium text-amber-700">Legacy copy · will be replaced</span>
                  )}
                </span>
                <span className="text-xs text-slate-500">{r.copy_count} copies</span>
              </label>
            </li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" className="btn-primary" disabled={picked.size === 0 || busy} onClick={distribute}>
          {busy ? "Creating copies…" : `Create / upgrade ${picked.size || ""} cop${picked.size === 1 ? "y" : "ies"}`}
        </button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {result && (
        <Notice tone="success">
          Created {result.created_count} new cop{result.created_count === 1 ? "y" : "ies"}
          {result.skipped_count > 0 && `, skipped ${result.skipped_count} current copies`}.
          {result.results.some((item) => item.reason?.startsWith("Reissued as")) && (
            <> Legacy copies were replaced. Download and redistribute the new files; old distributed files are not updated.</>
          )}
        </Notice>
      )}
    </section>
  );
}
