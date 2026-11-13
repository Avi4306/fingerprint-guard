import { useState } from "react";
import type { FormEvent } from "react";
import { Notice } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, apiGet, apiPost } from "../services/api";
import type { Recipient } from "../types";
import { formatDate } from "../utils/format";

export function RecipientsPage() {
  const recipients = useAsync(() => apiGet<Recipient[]>("/recipients"), []);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setSuccess(null);
    try {
      const created = await apiPost<Recipient>("/recipients/create", {
        display_name: name.trim(),
        email: email.trim() || null,
        notes: notes.trim(),
      });
      setSuccess(`Added ${created.display_name}.`);
      setName("");
      setEmail("");
      setNotes("");
      recipients.reload();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not add the recipient.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Recipients</h1>
        <p className="text-sm text-slate-500">
          Recipients are identified inside fingerprints by an opaque reference, not by their name.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <form onSubmit={submit} className="card space-y-4 lg:col-span-1">
          <h2 className="font-semibold">Add a recipient</h2>
          <div>
            <label className="label" htmlFor="rcp-name">Display name</label>
            <input id="rcp-name" className="input" required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div>
            <label className="label" htmlFor="rcp-email">Email (optional)</label>
            <input id="rcp-email" type="email" className="input" maxLength={254} value={email} onChange={(e) => setEmail(e.target.value)} />
          </div>
          <div>
            <label className="label" htmlFor="rcp-notes">Notes</label>
            <textarea id="rcp-notes" className="input" rows={3} maxLength={2000} value={notes} onChange={(e) => setNotes(e.target.value)} />
          </div>
          {error && <Notice tone="error">{error}</Notice>}
          {success && <Notice tone="success">{success}</Notice>}
          <button type="submit" className="btn-primary w-full" disabled={busy || !name.trim()}>
            {busy ? "Adding…" : "Add recipient"}
          </button>
        </form>

        <section className="card lg:col-span-2">
          <h2 className="font-semibold">All recipients</h2>
          {recipients.loading && <p className="mt-2 text-sm text-slate-500">Loading…</p>}
          {recipients.error && <Notice tone="error">{recipients.error}</Notice>}
          {recipients.data && recipients.data.length === 0 && (
            <p className="mt-2 text-sm text-slate-500">No recipients yet.</p>
          )}
          {recipients.data && recipients.data.length > 0 && (
            <div className="mt-3 overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200">
                <thead>
                  <tr>
                    <th className="th">Name</th>
                    <th className="th">Reference</th>
                    <th className="th">Copies</th>
                    <th className="th">Added</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {recipients.data.map((r) => (
                    <tr key={r.id}>
                      <td className="td">
                        <span className="font-medium">{r.display_name}</span>
                        {r.email && <span className="block text-xs text-slate-500">{r.email}</span>}
                      </td>
                      <td className="td font-mono text-xs">{r.reference}</td>
                      <td className="td tabular-nums">{r.copy_count}</td>
                      <td className="td text-xs">{formatDate(r.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
