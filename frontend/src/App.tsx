import { Route, Routes } from "react-router-dom";
import { RequireAuth, RequireRole } from "./components/Guards";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { LeaksPage } from "./pages/LeaksPage";
import { LoginPage } from "./pages/LoginPage";
import { RecipientsPage } from "./pages/RecipientsPage";
import { RobustnessPage } from "./pages/RobustnessPage";
import { UploadPage } from "./pages/UploadPage";

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <Layout />
          </RequireAuth>
        }
      >
        <Route index element={<DashboardPage />} />
        <Route
          path="upload"
          element={
            <RequireRole minimum="investigator">
              <UploadPage />
            </RequireRole>
          }
        />
        <Route
          path="recipients"
          element={
            <RequireRole minimum="investigator">
              <RecipientsPage />
            </RequireRole>
          }
        />
        <Route
          path="robustness"
          element={
            <RequireRole minimum="investigator">
              <RobustnessPage />
            </RequireRole>
          }
        />
        <Route
          path="leaks"
          element={
            <RequireRole minimum="investigator">
              <LeaksPage />
            </RequireRole>
          }
        />
      </Route>
      <Route path="*" element={<p className="p-8 text-sm text-slate-500">Page not found.</p>} />
    </Routes>
  );
}
