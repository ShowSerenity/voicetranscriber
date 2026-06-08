import { useState, useRef, useCallback } from "react";
import { useLocation } from "wouter";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Upload, Mic2, Clock, CheckCircle2, AlertCircle, Loader2, ChevronRight, Trash2, FileAudio } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { useToast } from "@/hooks/use-toast";
import { apiRequest, apiKeyHeader } from "@/lib/queryClient";
import { getPipelineUrl } from "@/lib/pipelineUrl";
import type { Session } from "@shared/schema";

const SPEAKER_COLORS = ["#7c5de8", "#06b6d4", "#10b981", "#f59e0b", "#ef4444", "#ec4899"];

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { label: string; className: string }> = {
    pending: { label: "Ожидание", className: "border-muted-foreground/30 text-muted-foreground" },
    processing: { label: "Обработка...", className: "border-blue-500/40 text-blue-400" },
    naming: { label: "Назначить имена", className: "border-amber-500/40 text-amber-400" },
    done: { label: "Готово", className: "border-emerald-500/40 text-emerald-400" },
    error: { label: "Ошибка", className: "border-red-500/40 text-red-400" },
  };
  const { label, className } = map[status] ?? map.pending;
  return <Badge variant="outline" className={`text-xs ${className}`}>{label}</Badge>;
}

function StatusIcon({ status }: { status: string }) {
  if (status === "processing") return <Loader2 className="w-4 h-4 animate-spin text-blue-400" />;
  if (status === "done") return <CheckCircle2 className="w-4 h-4 text-emerald-400" />;
  if (status === "error") return <AlertCircle className="w-4 h-4 text-red-400" />;
  if (status === "naming") return <Mic2 className="w-4 h-4 text-amber-400" />;
  return <Clock className="w-4 h-4 text-muted-foreground" />;
}

function formatDuration(s?: number | null) {
  if (!s) return null;
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${sec.toString().padStart(2, "0")}`;
}

export default function HomePage() {
  const [, setLocation] = useLocation();
  const [dragOver, setDragOver] = useState(false);
  const [language, setLanguage] = useState("auto");
  const [backend, setBackend] = useState("speechbrain");
  const [numSpeakers, setNumSpeakers] = useState(2);
  const fileRef = useRef<HTMLInputElement>(null);
  const { toast } = useToast();
  const qc = useQueryClient();

  const { data: sessions = [], isLoading } = useQuery<Session[]>({
    queryKey: ["/api/sessions"],
    queryFn: () => apiRequest("GET", "/api/sessions").then(r => r.json()),
    refetchInterval: 3000,
  });

  const processMutation = useMutation({
    mutationFn: async (file: File) => {
      // If running on localhost, use the server-side pipeline proxy (Node -> Python).
      // If running on pplx.app, the browser must reach the pipeline directly via ngrok.
      const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";

      if (isLocal) {
        // Local mode: send to Node.js server which proxies to pipeline at 127.0.0.1:8765
        const form = new FormData();
        form.append("audio", file);
        form.append("language", language);
        form.append("diarBackend", backend);
        form.append("numSpeakers", String(numSpeakers));
        const headers = await apiKeyHeader();
        const res = await fetch("/api/process", { method: "POST", body: form, headers });
        if (!res.ok) throw new Error(await res.text());
        return res.json() as Promise<{ sessionId: number }>;
      }

      // Published (pplx.app) mode: browser calls pipeline directly via ngrok
      const pipelineUrl = getPipelineUrl();
      if (!pipelineUrl) {
        throw new Error("Pipeline URL не настроен. Нажми на 'Pipeline не настроен' в шапке и введи ngrok-адрес.");
      }

      const form = new FormData();
      form.append("audio", file);
      form.append("language", language);
      form.append("diar_backend", backend);
      form.append("num_speakers", String(numSpeakers));

      const pipelineRes = await fetch(`${pipelineUrl}/process-form`, {
        method: "POST",
        body: form,
        headers: { "ngrok-skip-browser-warning": "1" },
      });
      if (!pipelineRes.ok) throw new Error(`Pipeline: ${await pipelineRes.text()}`);
      const pipelineData = await pipelineRes.json();

      const headers = await apiKeyHeader();
      const res = await fetch("/api/process-result", {
        method: "POST",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          language,
          diarBackend: backend,
          result: pipelineData,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json() as Promise<{ sessionId: number }>;
    },
    onSuccess: (data) => {
      qc.invalidateQueries({ queryKey: ["/api/sessions"] });
      toast({ title: "Файл загружен", description: "Обработка началась..." });
      setLocation(`/session/${data.sessionId}`);
    },
    onError: (e: any) => {
      toast({ title: "Ошибка", description: e.message, variant: "destructive" });
    },
  });

  const handleFile = useCallback((file: File) => {
    const allowed = ["audio/", "video/"];
    if (!allowed.some(m => file.type.startsWith(m)) && !file.name.match(/\.(wav|mp3|m4a|flac|ogg|opus|webm|mp4)$/i)) {
      toast({ title: "Неверный формат", description: "Поддерживаются: WAV, MP3, M4A, FLAC, OGG, OPUS, WEBM", variant: "destructive" });
      return;
    }
    processMutation.mutate(file);
  }, [processMutation, toast]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const processing = sessions.filter(s => s.status === "processing");
  const naming = sessions.filter(s => s.status === "naming");
  const done = sessions.filter(s => s.status === "done");
  const errors = sessions.filter(s => s.status === "error");

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 space-y-8">
      {/* Hero / Upload */}
      <div>
        <h1 className="text-xl font-semibold mb-1">Транскрипция аудио</h1>
        <p className="text-sm text-muted-foreground mb-6">Загрузи аудио → получи транскрипт с разбивкой по спикерам</p>

        {/* Settings */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-4">
          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Язык</Label>
            <Select value={language} onValueChange={setLanguage}>
              <SelectTrigger data-testid="select-language" className="h-9 bg-card">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">Авто (определить)</SelectItem>
                <SelectItem value="ru">Русский</SelectItem>
                <SelectItem value="kk">Казахский</SelectItem>
                <SelectItem value="en">Английский</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Диаризация</Label>
            <Select value={backend} onValueChange={setBackend}>
              <SelectTrigger data-testid="select-backend" className="h-9 bg-card">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="speechbrain">SpeechBrain ECAPA</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Спикеров: {numSpeakers}</Label>
            <div className="flex items-center gap-2 h-9">
              <Slider
                data-testid="slider-speakers"
                min={1} max={8} step={1}
                value={[numSpeakers]}
                onValueChange={([v]) => setNumSpeakers(v)}
                className="flex-1"
              />
            </div>
          </div>
        </div>

        {/* Drop zone */}
        <div
          className={`drop-zone p-10 flex flex-col items-center justify-center gap-4 cursor-pointer ${dragOver ? "drag-over" : ""} ${processMutation.isPending ? "opacity-60 pointer-events-none" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => fileRef.current?.click()}
          data-testid="drop-zone"
        >
          <input
            ref={fileRef}
            type="file"
            accept=".wav,.mp3,.m4a,.flac,.ogg,.opus,.webm,.mp4,audio/*"
            className="hidden"
            onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
            data-testid="input-file"
          />
          {processMutation.isPending ? (
            <>
              <Loader2 className="w-10 h-10 text-primary animate-spin" />
              <p className="text-sm text-muted-foreground">Загрузка файла...</p>
            </>
          ) : (
            <>
              <div className="w-14 h-14 rounded-2xl bg-primary/10 flex items-center justify-center">
                <Upload className="w-7 h-7 text-primary" />
              </div>
              <div className="text-center">
                <p className="text-sm font-medium">Перетащи аудио сюда</p>
                <p className="text-xs text-muted-foreground mt-1">или нажми для выбора файла</p>
                <p className="text-xs text-muted-foreground">WAV · MP3 · M4A · FLAC · OGG · WEBM</p>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Attention panels */}
      {naming.length > 0 && (
        <Card className="border-amber-500/30 bg-amber-500/5">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm flex items-center gap-2">
              <Mic2 className="w-4 h-4 text-amber-400" />
              Требуется назначить имена
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            {naming.map(s => (
              <button
                key={s.id}
                onClick={() => setLocation(`/session/${s.id}`)}
                className="w-full flex items-center justify-between p-3 rounded-lg bg-card hover:bg-muted/50 transition-colors"
                data-testid={`button-naming-${s.id}`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <FileAudio className="w-4 h-4 text-amber-400 shrink-0" />
                  <span className="text-sm truncate">{s.filename}</span>
                </div>
                <ChevronRight className="w-4 h-4 text-muted-foreground shrink-0" />
              </button>
            ))}
          </CardContent>
        </Card>
      )}

      {/* Sessions list */}
      {sessions.length > 0 && (
        <div>
          <h2 className="text-sm font-medium text-muted-foreground mb-3">История</h2>
          <div className="space-y-2">
            {isLoading ? (
              Array(3).fill(0).map((_, i) => (
                <div key={i} className="h-16 rounded-xl bg-card animate-pulse" />
              ))
            ) : (
              sessions.map(s => (
                <button
                  key={s.id}
                  onClick={() => setLocation(`/session/${s.id}`)}
                  className="w-full flex items-center gap-3 p-3 rounded-xl bg-card border border-border hover:border-primary/30 hover:bg-muted/30 transition-all text-left fade-up"
                  data-testid={`card-session-${s.id}`}
                >
                  <StatusIcon status={s.status} />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium truncate">{s.filename}</p>
                    <p className="text-xs text-muted-foreground">
                      {new Date(s.createdAt).toLocaleString("ru")}
                      {s.durationSeconds && <span className="ml-2">{formatDuration(s.durationSeconds)}</span>}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <StatusBadge status={s.status} />
                    <ChevronRight className="w-4 h-4 text-muted-foreground" />
                  </div>
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {sessions.length === 0 && !isLoading && (
        <div className="text-center py-12 text-muted-foreground">
          <FileAudio className="w-12 h-12 mx-auto mb-3 opacity-30" />
          <p className="text-sm">Ещё не было транскрипций</p>
          <p className="text-xs mt-1">Загрузи аудиофайл выше чтобы начать</p>
        </div>
      )}
    </div>
  );
}
