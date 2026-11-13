import type { ReactNode } from "react";
import { Navigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";
import type { Role } from "../types";

export function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) return <p className="p-8 text-sm text-slate-500">Loading…</p>;
  if (!user) return <Navigate to="/login" replace />;
  return <>{children}</>;
}

export function RequireRole({ minimum, children }: { minimum: Role; children: ReactNode }) {
  const { can } = useAuth();
  if (!can(minimum)) {
    return (
      <div className="card max-w-xl">
        <h2 className="text-lg font-semibold">Access restricted</h2>
        <p className="mt-2 text-sm text-slate-600">
          Your role does not include this page. Ask an administrator if you need access.
        </p>
      </div>
    );
  }
  return <>{children}</>;
}
