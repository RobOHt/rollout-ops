import { Activity, Cpu, ExternalLink, GitBranch, ShieldCheck } from 'lucide-react';

export type ActiveTab = 'fleet' | 'eval' | 'lifecycle';

interface HeaderProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
}

export function Header({ activeTab, onSelectTab }: HeaderProps) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path
                d="M3 16L8 8L13 15L17 6L21 12"
                stroke="#d8ae3c"
                strokeWidth="2.3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="8" cy="8" r="2" fill="#f5f4ef" />
              <circle cx="17" cy="6" r="2" fill="#f5f4ef" />
            </svg>
          </div>
          <div>
            <div className="brand-title">Rollout Ops</div>
            <div className="brand-subtitle">
              World-Model MLOps Control Plane · Distributional CI Gate · Reproducibility Lab
            </div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Workbench sections">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'fleet' ? 'active' : ''}`}
            onClick={() => onSelectTab('fleet')}
            data-testid="tab-fleet"
          >
            <Cpu size={15} />
            1. Inference Fleet Control Plane
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'eval' ? 'active' : ''}`}
            onClick={() => onSelectTab('eval')}
            data-testid="tab-eval"
          >
            <Activity size={15} />
            2. Distributional CI Eval Gate
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'lifecycle' ? 'active' : ''}`}
            onClick={() => onSelectTab('lifecycle')}
            data-testid="tab-lifecycle"
          >
            <GitBranch size={15} />
            3. Ancestry, Bit-Repro &amp; GPU Spend
          </button>
        </nav>

        <div className="topbar-meta">
          <span className="meta-pill" title="Python CLI and browser TypeScript engine verified against identical golden fixtures">
            <ShieldCheck size={13} color="#186a46" />
            Py ↔ TS Parity
          </span>
          <a
            className="meta-pill"
            href="https://github.com/RobOHt/rollout-ops"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
            <ExternalLink size={12} />
          </a>
        </div>
      </div>
    </header>
  );
}
