import type { Role } from "../types";

// Must match the backend role hierarchy in app/services/auth.py.
export const ROLE_RANK: Record<Role, number> = {
  viewer: 0,
  investigator: 1,
  admin: 2,
};

// Client-side checks only control what is shown. The backend enforces every permission.
export function hasRole(actual: Role | undefined, minimum: Role): boolean {
  if (!actual) return false;
  return ROLE_RANK[actual] >= ROLE_RANK[minimum];
}
