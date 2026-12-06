import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { ToastProvider } from "./components/ui";
import { AppProvider } from "./hooks/useApp";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import AdminPage from "./pages/AdminPage";
import LoginPage from "./pages/LoginPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import BatchPage from "./pages/BatchPage";
import DashboardPage from "./pages/DashboardPage";
import HistoryPage from "./pages/HistoryPage";
import InspectPage from "./pages/InspectPage";
import PlannerPage from "./pages/PlannerPage";
import ReportsPage from "./pages/ReportsPage";
import SettingsPage from "./pages/SettingsPage";
import { EmptyState, LoadingBlock } from "./components/ui";
import { Link } from "react-router-dom";

function NotFound() {
  return <EmptyState title="Page not found" action={<Link className="btn-primary" to="/">Back to dashboard</Link>}>That page does not exist.</EmptyState>;
}

function Gate() {
  const { user, checking } = useAuth();
  if (checking) return <div className="grid min-h-screen place-items-center"><LoadingBlock label="Checking your session..." /></div>;
  if (!user) return <LoginPage />;
  return (
    <AppProvider>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<DashboardPage />} />
              <Route path="inspect" element={<InspectPage />} />
              <Route path="batch" element={<BatchPage />} />
              <Route path="history" element={<HistoryPage />} />
              <Route path="analytics" element={<AnalyticsPage />} />
              <Route path="maintenance" element={<PlannerPage />} />
              <Route path="reports" element={<ReportsPage />} />
              <Route path="settings" element={<SettingsPage />} />
              <Route path="admin" element={user.role === "admin" ? <AdminPage /> : <EmptyState title="Administrators only">Ask the administrator if you need access to this page.</EmptyState>} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
    </AppProvider>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ToastProvider>
        <AuthProvider>
          <Gate />
        </AuthProvider>
      </ToastProvider>
    </BrowserRouter>
  );
}
