import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Bot,
  FileUp,
  GitBranch,
  LayoutDashboard,
} from "lucide-react";
import { api } from "./services/api";
import type { GraphStats, HealthResponse } from "./types/api";
import { DashboardPage } from "./pages/DashboardPage";
import { AssistantPage } from "./pages/AssistantPage";
import { DocumentExplorerPage } from "./pages/DocumentExplorerPage";
import { KnowledgeGraphPage } from "./pages/KnowledgeGraphPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { IngestionPage } from "./pages/IngestionPage";

type PageKey = "dashboard" | "assistant" | "explorer" | "graph" | "evaluation" | "ingestion";

const NAV_ITEMS: { key: PageKey; label: string; icon: typeof LayoutDashboard }[] = [
  { key: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { key: "assistant", label: "AI Assistant", icon: Bot },
  { key: "explorer", label: "Document Explorer", icon: BookOpen },
  { key: "graph", label: "Knowledge Graph", icon: GitBranch },
  { key: "evaluation", label: "Evaluation", icon: BarChart3 },
  { key: "ingestion", label: "Ingestion", icon: FileUp },
];

export default function App() {
  const [activePage, setActivePage] = useState<PageKey>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [graphStats, setGraphStats] = useState<GraphStats | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshHealth = useCallback(() => {
    api.health()
      .then((h) => {
        setHealth(h);
        setError(null);
      })
      .catch((e: Error) => setError(e.message));
    api.graphStats().then(setGraphStats).catch(() => {});
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  return (
    <div className="layout">
      <aside className="sidebar">
        <div>
          <div className="brand">SPEC INTELLIGENCE</div>
          <div className="brand-sub">Multimodal Engineering RAG</div>
        </div>
        <nav className="nav">
          {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              className={`nav-btn ${activePage === key ? "active" : ""}`}
              onClick={() => setActivePage(key)}
            >
              <Icon size={16} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
      </aside>

      <main className="main">
        <header className="header">
          <h1>{NAV_ITEMS.find((n) => n.key === activePage)?.label}</h1>
          <span className={`badge ${health ? "ok" : "err"}`}>
            <Activity size={14} />
            {health ? `Backend Online (${health.version})` : `Backend Offline${error ? `: ${error}` : ""}`}
          </span>
        </header>

        {activePage === "dashboard" && <DashboardPage health={health} graphStats={graphStats} />}
        {activePage === "assistant" && <AssistantPage />}
        {activePage === "explorer" && <DocumentExplorerPage />}
        {activePage === "graph" && <KnowledgeGraphPage />}
        {activePage === "evaluation" && <EvaluationPage />}
        {activePage === "ingestion" && <IngestionPage onRefreshHealth={refreshHealth} />}
      </main>
    </div>
  );
}
