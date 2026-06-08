import { Link, useLocation } from "wouter";
import { Mic2, Database, FileAudio, Sun, Moon, Settings2, ExternalLink, Check, X } from "lucide-react";
import { useState, useEffect, useRef } from "react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { getPipelineUrl, setPipelineUrl, checkPipelineHealth } from "@/lib/pipelineUrl";

function WaveformIcon() {
  return (
    <div className="flex items-end gap-0.5 h-5">
      {[3, 5, 8, 5, 3].map((h, i) => (
        <div
          key={i}
          className="waveform-bar w-1"
          style={{ height: `${h * 2}px` }}
        />
      ))}
    </div>
  );
}

// ── Pipeline URL config popover ───────────────────────────────────────────────

function PipelineConfig({ onClose }: { onClose: () => void }) {
  const [url, setUrl] = useState(getPipelineUrl());
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<"ok" | "fail" | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  async function handleTest() {
    setTesting(true);
    setTestResult(null);
    const ok = await checkPipelineHealth(url.trim().replace(/\/$/, ""));
    setTestResult(ok ? "ok" : "fail");
    setTesting(false);
  }

  function handleSave() {
    setPipelineUrl(url);
    onClose();
    // Force page reload so status check picks up new URL immediately
    window.location.reload();
  }

  return (
    <div className="absolute right-0 top-full mt-2 w-80 rounded-xl border border-border bg-card shadow-xl z-50 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium">Pipeline URL</span>
        <Button variant="ghost" size="icon" className="h-6 w-6 -mr-1" onClick={onClose}>
          <X className="w-3.5 h-3.5" />
        </Button>
      </div>

      <div className="space-y-1.5">
        <Label className="text-xs text-muted-foreground">
          ngrok или другой публичный HTTPS-адрес
        </Label>
        <Input
          ref={inputRef}
          value={url}
          onChange={e => { setUrl(e.target.value); setTestResult(null); }}
          placeholder="https://xxxx.ngrok-free.app"
          className="h-8 text-sm font-mono bg-background"
          onKeyDown={e => e.key === "Enter" && handleSave()}
        />
      </div>

      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          className="h-7 text-xs flex-1"
          onClick={handleTest}
          disabled={!url.trim() || testing}
        >
          {testing ? "Проверка..." : "Проверить"}
        </Button>
        <Button
          size="sm"
          className="h-7 text-xs flex-1"
          onClick={handleSave}
          disabled={!url.trim()}
        >
          Сохранить
        </Button>
      </div>

      {testResult === "ok" && (
        <p className="text-xs text-emerald-400 flex items-center gap-1">
          <Check className="w-3 h-3" /> Pipeline доступен
        </p>
      )}
      {testResult === "fail" && (
        <p className="text-xs text-red-400">
          Не удалось подключиться. Проверь что ngrok запущен и URL верный.
        </p>
      )}

      <div className="pt-1 border-t border-border text-xs text-muted-foreground space-y-1">
        <p>Как получить URL:</p>
        <code className="block bg-background rounded px-2 py-1 text-[10px]">ngrok http 8765</code>
        <p>Скопируй "Forwarding" адрес сюда.</p>
      </div>
    </div>
  );
}

// ── Main Layout ───────────────────────────────────────────────────────────────

export default function Layout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [pipelineOnline, setPipelineOnline] = useState(false);
  const [showConfig, setShowConfig] = useState(false);
  const configRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("light", theme === "light");
  }, [theme]);

  // Check pipeline status directly from the browser using the stored URL
  useEffect(() => {
    let cancelled = false;

    async function check() {
      const url = getPipelineUrl();
      if (!url) { setPipelineOnline(false); return; }
      const ok = await checkPipelineHealth(url);
      if (!cancelled) setPipelineOnline(ok);
    }

    check();
    const id = setInterval(check, 10000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  // Close config popover on outside click
  useEffect(() => {
    function handler(e: MouseEvent) {
      if (configRef.current && !configRef.current.contains(e.target as Node)) {
        setShowConfig(false);
      }
    }
    if (showConfig) document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [showConfig]);

  const navItems = [
    { href: "/", icon: FileAudio, label: "Транскрипции" },
    { href: "/voice-bank", icon: Database, label: "База голосов" },
  ];

  const hasPipelineUrl = !!getPipelineUrl();

  return (
    <div className="min-h-screen flex flex-col bg-background">
      {/* Header */}
      <header className="sticky top-0 z-50 border-b border-border bg-card/80 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
          {/* Logo */}
          <Link href="/">
            <a className="flex items-center gap-2.5 hover:opacity-80 transition-opacity">
              <div className="w-8 h-8 rounded-lg bg-primary/20 flex items-center justify-center">
                <Mic2 className="w-4 h-4 text-primary" />
              </div>
              <span className="font-semibold text-sm tracking-tight">VoiceTranscriber</span>
            </a>
          </Link>

          {/* Nav */}
          <nav className="hidden sm:flex items-center gap-1">
            {navItems.map(({ href, icon: Icon, label }) => (
              <Link key={href} href={href}>
                <a className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm transition-colors ${
                  location === href
                    ? "bg-primary/15 text-primary font-medium"
                    : "text-muted-foreground hover:text-foreground hover:bg-muted"
                }`}>
                  <Icon className="w-3.5 h-3.5" />
                  {label}
                </a>
              </Link>
            ))}
          </nav>

          {/* Right */}
          <div className="flex items-center gap-2">
            {/* Pipeline status + config trigger */}
            <div className="hidden sm:flex items-center gap-1.5 relative" ref={configRef}>
              <button
                onClick={() => setShowConfig(s => !s)}
                className="flex items-center gap-1.5 px-2 py-1 rounded-md hover:bg-muted/50 transition-colors cursor-pointer"
                title="Настроить Pipeline URL"
              >
                {pipelineOnline ? (
                  <>
                    <WaveformIcon />
                    <span className="text-xs text-muted-foreground">Pipeline</span>
                    <Badge variant="outline" className="text-xs border-emerald-500/40 text-emerald-400 h-4 px-1.5">
                      online
                    </Badge>
                  </>
                ) : (
                  <>
                    <div className="w-1.5 h-1.5 rounded-full bg-muted-foreground" />
                    <span className="text-xs text-muted-foreground">
                      Pipeline {hasPipelineUrl ? "offline" : "не настроен"}
                    </span>
                    <Settings2 className="w-3 h-3 text-muted-foreground/60" />
                  </>
                )}
              </button>

              {showConfig && <PipelineConfig onClose={() => setShowConfig(false)} />}
            </div>

            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              onClick={() => setTheme(t => t === "dark" ? "light" : "dark")}
              data-testid="button-theme-toggle"
            >
              {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </Button>
          </div>
        </div>
      </header>

      {/* Main */}
      <main className="flex-1">
        {children}
      </main>

      {/* Mobile nav */}
      <nav className="sm:hidden sticky bottom-0 border-t border-border bg-card/90 backdrop-blur-md">
        <div className="flex">
          {navItems.map(({ href, icon: Icon, label }) => (
            <Link key={href} href={href}>
              <a className={`flex-1 flex flex-col items-center gap-1 py-2.5 text-xs transition-colors ${
                location === href
                  ? "text-primary"
                  : "text-muted-foreground"
              }`}>
                <Icon className="w-5 h-5" />
                {label}
              </a>
            </Link>
          ))}
        </div>
      </nav>
    </div>
  );
}
