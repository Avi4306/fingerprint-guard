import { useAuth } from "../auth/AuthContext";
import { Notice, StatCard, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { apiGet } from "../services/api";
import type { DashboardData, ModelStatus } from "../types";
import { formatDate } from "../utils/format";

export function DashboardPage() {
  const { can } = useAuth();
  const dashboard = useAsync(() => apiGet<DashboardData>("/dashboard"), []);
  const model = useAsync(() => apiGet<ModelStatus>("/models/status"), []);

  if (dashboard.loading) return <p className="text-sm text-slate-500">Loading dashboard…</p>;
  if (dashboard.error || !dashboard.data) {
    return <Notice tone="error">Could not load the dashboard: {dashboard.error}</Notice>;
  }

  const { stats, recent_activity } = dashboard.data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold">Overview</h1>
        <p className="text-sm text-slate-500">Source images, recipients, copies and leak investigations.</p>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <StatCard label="Source images" value={stats.total_images} />
        <StatCard label="Recipients" value={stats.total_recipients} />
        <StatCard label="Fingerprinted copies" value={stats.total_copies} />
        <StatCard label="Investigations" value={stats.total_investigations} />
        <StatCard label="Detections" value={stats.successful_detections} hint="Exact or probable source" />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <section className="card lg:col-span-1">
          <h2 className="font-semibold">Watermark model</h2>
          {model.loading && <p className="mt-2 text-sm text-slate-500">Checking…</p>}
          {model.error && <p className="mt-2 text-sm text-red-700">{model.error}</p>}
          {model.data && (
            <dl className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Engine</dt>
                <dd className="font-mono">{model.data.engine}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Neural model</dt>
                <dd>
                  <StatusBadge ok={model.data.usable} okText={model.data.kind} badText="not usable" />
                </dd>
              </div>
              {model.data.train_steps !== null && (
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Training steps</dt>
                  <dd>{model.data.train_steps}</dd>
                </div>
              )}
              {model.data.val_ber !== null && (
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Validation BER</dt>
                  <dd>{model.data.val_ber.toFixed(4)}</dd>
                </div>
              )}
            </dl>
          )}
          {model.data?.notes.map((note) => (
            <p key={note} className="mt-2 text-xs text-slate-500">{note}</p>
          ))}
        </section>

        <section className="card lg:col-span-2">
          <h2 className="font-semibold">Recent activity</h2>
          {recent_activity.length === 0 ? (
            <p className="mt-2 text-sm text-slate-500">No activity yet.</p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-100">
              {recent_activity.map((entry) => (
                <li key={entry.id} className="py-2">
                  <p className="text-sm">{entry.summary}</p>
                  <p className="text-xs text-slate-400">{formatDate(entry.created_at)}</p>
                </li>
              ))}
            </ul>
          )}
          {!can("investigator") && (
            <p className="mt-4 text-xs text-slate-500">
              Your role is read-only. Recipient details and original files are restricted to investigators.
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
