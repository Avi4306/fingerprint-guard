import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";
import type { Role } from "../types";

const NAV: { to: string; label: string; minimum: Role }[] = [
  { to: "/", label: "Dashboard", minimum: "viewer" },
  { to: "/upload", label: "Images & copies", minimum: "investigator" },
  { to: "/recipients", label: "Recipients", minimum: "investigator" },
  { to: "/robustness", label: "Robustness", minimum: "investigator" },
  { to: "/leaks", label: "Leak investigations", minimum: "investigator" },
];

export function Layout() {
  const { user, can, logout } = useAuth();

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-6">
            <span className="font-semibold tracking-tight">Fingerprint Guard</span>
            <nav className="flex flex-wrap gap-1" aria-label="Main">
              {NAV.filter((item) => can(item.minimum)).map((item) => (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === "/"}
                  className={({ isActive }) =>
                    `rounded-md px-3 py-1.5 text-sm ${
                      isActive ? "bg-brand-50 font-medium text-brand-700" : "text-slate-600 hover:bg-slate-100"
                    }`
                  }
                >
                  {item.label}
                </NavLink>
              ))}
            </nav>
          </div>
          <div className="flex items-center gap-3 text-sm">
            <span className="text-slate-500">
              {user?.username} <span className="text-xs uppercase text-slate-400">({user?.role})</span>
            </span>
            <button className="btn-secondary" onClick={() => void logout()}>
              Sign out
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">
        <Outlet />
      </main>
    </div>
  );
}
