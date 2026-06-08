import { useState, useEffect } from "react";
import { useParams, useLocation } from "wouter";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft, Download, Loader2, CheckCircle2, AlertCircle,
  UserCheck, Save, Mic2, Volume2, Clock
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { useToast } from "@/hooks/use-toast";
import { apiRequest } from "@/lib/queryClient";
import type { Session, Segment, SessionSpeaker, Speaker } from "@shared/schema";

const SPK_COLORS = [
  "#7c5de8", "#06b6d4", "#10b981", "#f59e0b",
  "#ef4444", "#ec4899", "#14b8a6", "#a855f7"
];

function getSpeakerColor(index: number) {
  return SPK_COLORS[index % SPK_COLORS.length];
}

function formatTime(s: number) {
  const t = Math.round(s);
  const m = Math.floor(t / 60);
  const sec = t % 60;
  return `${m.toString().padStart(2, "0")}:${sec.toString().padStart(2, "0")}`;
}

function ProcessingState({ filename }: { filename: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-24 gap-6">
      <div className="relative">
        <div className="w-20 h-20 rounded-full bg-primary/10 flex items-center justify-center">
          <Mic2 className="w-10 h-10 text-primary" />
        </div>
        <Loader2 className="w-5 h-5 absolute bottom-0 right-0 text-primary animate-spin" />
      </div>
      <div className="text-center">
        <p className="font-medium">Обрабатывается...</p>
        <p className="text-sm text-muted-foreground mt-1 max-w-xs">{filename}</p>
        <p className="text-xs text-muted-foreground mt-2">Диаризация + транскрипция займут 1–5 минут</p>
      </div>
      <div className="flex items-end gap-1 h-8">
        {Array(7).fill(0).map((_, i) => (
          <div
            key={i}
            className="waveform-bar w-2 rounded-sm"
            style={{ animationDelay: `${i * 0.12}s` }}
          />
        ))}
      </div>
    </div>
  );
}

function ErrorState({ message }: { message?: string | null }) {
  return (
    <div className="flex flex-col items-center justify-center py-24 gap-4">
      <AlertCircle className="w-12 h-12 text-destructive" />
      <div className="text-center">
        <p className="font-medium text-destructive">Ошибка обработки</p>
        {message && <p className="text-sm text-muted-foreground mt-2 max-w-sm font-mono">{message}</p>}
      </div>
    </div>
  );
}

interface SpeakerAssignment {
  sessionSpeakerId: number;
  speakerId: string;
  currentName: string;
  name: string;
  saveToBank: boolean;
  color: string;
  matchScore?: number | null;
  matchedBankId?: number | null;
}

export default function SessionPage() {
  const { id } = useParams<{ id: string }>();
  const [, setLocation] = useLocation();
  const { toast } = useToast();
  const qc = useQueryClient();
  const sessionId = parseInt(id!);

  const { data: session, isLoading: sessionLoading } = useQuery<Session>({
    queryKey: ["/api/sessions", sessionId],
    queryFn: () => apiRequest("GET", `/api/sessions/${sessionId}`).then(r => r.json()),
    refetchInterval: (q) => {
      const s = q.state.data;
      return s?.status === "processing" || s?.status === "pending" ? 2000 : false;
    },
  });

  const { data: segs = [] } = useQuery<Segment[]>({
    queryKey: ["/api/sessions", sessionId, "segments"],
    queryFn: () => apiRequest("GET", `/api/sessions/${sessionId}/segments`).then(r => r.json()),
    enabled: !!session && session.status !== "processing",
  });

  const { data: sessionSpeakers = [] } = useQuery<SessionSpeaker[]>({
    queryKey: ["/api/sessions", sessionId, "speakers"],
    queryFn: () => apiRequest("GET", `/api/sessions/${sessionId}/speakers`).then(r => r.json()),
    enabled: !!session && session.status !== "processing",
  });

  const { data: bankSpeakers = [] } = useQuery<Speaker[]>({
    queryKey: ["/api/speakers"],
    queryFn: () => apiRequest("GET", "/api/speakers").then(r => r.json()),
  });

  const [assignments, setAssignments] = useState<SpeakerAssignment[]>([]);

  useEffect(() => {
    if (sessionSpeakers.length > 0 && assignments.length === 0) {
      setAssignments(
        sessionSpeakers.map((ss, i) => ({
          sessionSpeakerId: ss.id,
          speakerId: ss.speakerId,
          currentName: ss.speakerName,
          name: ss.speakerName,
          saveToBank: !ss.matchedBankId, // suggest save if unknown
          color: getSpeakerColor(i),
          matchScore: ss.matchScore,
          matchedBankId: ss.matchedBankId,
        }))
      );
    }
  }, [sessionSpeakers]);

  const assignMutation = useMutation({
    mutationFn: () =>
      apiRequest("POST", `/api/sessions/${sessionId}/assign-names`, {
        assignments: assignments.map(a => ({
          sessionSpeakerId: a.sessionSpeakerId,
          name: a.name.trim() || a.speakerId,
          saveToBank: a.saveToBank,
        })),
      }).then(r => r.json()),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["/api/sessions", sessionId] });
      qc.invalidateQueries({ queryKey: ["/api/sessions", sessionId, "segments"] });
      qc.invalidateQueries({ queryKey: ["/api/speakers"] });
      toast({ title: "Имена сохранены", description: "Транскрипт обновлён" });
    },
    onError: (e: any) => {
      toast({ title: "Ошибка", description: e.message, variant: "destructive" });
    },
  });

  // Build color map for transcript
  const colorMap: Record<string, string> = {};
  assignments.forEach(a => { colorMap[a.speakerId] = a.color; });

  const displayNameMap: Record<string, string> = {};
  assignments.forEach(a => { displayNameMap[a.speakerId] = a.name || a.currentName; });

  // Group segments by speaker blocks
  const grouped: Array<{ speakerId: string; name: string; color: string; startSeconds: number; endSeconds: number; lines: Segment[] }> = [];
  for (const seg of segs) {
    const last = grouped[grouped.length - 1];
    if (last && last.speakerId === seg.speakerId) {
      last.lines.push(seg);
      last.endSeconds = seg.endSeconds;
    } else {
      grouped.push({
        speakerId: seg.speakerId,
        name: displayNameMap[seg.speakerId] ?? seg.speakerName ?? seg.speakerId,
        color: colorMap[seg.speakerId] ?? SPK_COLORS[0],
        startSeconds: seg.startSeconds,
        endSeconds: seg.endSeconds,
        lines: [seg],
      });
    }
  }

  if (sessionLoading || !session) {
    return (
      <div className="max-w-4xl mx-auto px-4 py-8 space-y-4">
        {Array(4).fill(0).map((_, i) => <Skeleton key={i} className="h-16 w-full" />)}
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto px-4 py-6 space-y-6">
      {/* Header */}
      <div className="flex items-start gap-3">
        <Button
          variant="ghost" size="icon" className="h-8 w-8 mt-0.5 shrink-0"
          onClick={() => setLocation("/")}
          data-testid="button-back"
        >
          <ArrowLeft className="w-4 h-4" />
        </Button>
        <div className="flex-1 min-w-0">
          <h1 className="text-base font-semibold truncate">{session.filename}</h1>
          <p className="text-xs text-muted-foreground">
            {new Date(session.createdAt).toLocaleString("ru")}
            {session.durationSeconds && <span className="ml-2"><Clock className="inline w-3 h-3 mb-0.5 mr-0.5" />{Math.floor(session.durationSeconds / 60)}:{String(Math.round(session.durationSeconds % 60)).padStart(2, "0")}</span>}
          </p>
        </div>
        {session.status === "done" && (
          <Button
            variant="outline" size="sm" className="shrink-0"
            onClick={() => window.open(`/api/sessions/${sessionId}/export`, "_blank")}
            data-testid="button-export"
          >
            <Download className="w-3.5 h-3.5 mr-1.5" />
            Скачать TXT
          </Button>
        )}
      </div>

      {session.status === "processing" || session.status === "pending" ? (
        <ProcessingState filename={session.filename} />
      ) : session.status === "error" ? (
        <ErrorState message={session.errorMessage} />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Speaker name assignment */}
          <div className="lg:col-span-1 space-y-4">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm flex items-center gap-2">
                  <UserCheck className="w-4 h-4 text-primary" />
                  Спикеры
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {assignments.map((a, i) => (
                  <div key={a.sessionSpeakerId} className="space-y-2 pb-3 border-b border-border last:border-0 last:pb-0" data-testid={`speaker-assignment-${i}`}>
                    <div className="flex items-center gap-2">
                      <div className="w-3 h-3 rounded-full shrink-0" style={{ background: a.color }} />
                      <span className="text-xs font-mono text-muted-foreground">{a.speakerId}</span>
                      {a.matchScore && a.matchScore > 0.55 && (
                        <Badge variant="outline" className="text-xs border-emerald-500/40 text-emerald-400 ml-auto h-4 px-1.5">
                          {Math.round(a.matchScore * 100)}% совпадение
                        </Badge>
                      )}
                    </div>
                    <Input
                      value={a.name}
                      onChange={e => setAssignments(prev => prev.map((x, j) => j === i ? { ...x, name: e.target.value } : x))}
                      placeholder={`Имя для ${a.speakerId}`}
                      className="h-8 text-sm"
                      data-testid={`input-speaker-name-${i}`}
                    />
                    {session.status === "naming" && (
                      <div className="flex items-center gap-2">
                        <Switch
                          id={`save-${i}`}
                          checked={a.saveToBank}
                          onCheckedChange={v => setAssignments(prev => prev.map((x, j) => j === i ? { ...x, saveToBank: v } : x))}
                          data-testid={`switch-save-${i}`}
                        />
                        <Label htmlFor={`save-${i}`} className="text-xs text-muted-foreground cursor-pointer">
                          Сохранить голос в базу
                        </Label>
                      </div>
                    )}
                    {/* Suggest from bank */}
                    {bankSpeakers.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {bankSpeakers.slice(0, 4).map(bs => (
                          <button
                            key={bs.id}
                            onClick={() => setAssignments(prev => prev.map((x, j) => j === i ? { ...x, name: bs.name } : x))}
                            className="text-xs px-2 py-0.5 rounded-full border border-border hover:border-primary/40 hover:bg-primary/5 transition-colors"
                            data-testid={`button-bank-suggest-${bs.id}`}
                          >
                            {bs.name}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}

                {(session.status === "naming" || session.status === "done") && (
                  <Button
                    onClick={() => assignMutation.mutate()}
                    disabled={assignMutation.isPending}
                    className="w-full h-9 text-sm"
                    data-testid="button-save-names"
                  >
                    {assignMutation.isPending ? (
                      <Loader2 className="w-4 h-4 animate-spin mr-2" />
                    ) : (
                      <Save className="w-4 h-4 mr-2" />
                    )}
                    Сохранить имена
                  </Button>
                )}
              </CardContent>
            </Card>

            {/* Stats */}
            {segs.length > 0 && (
              <Card>
                <CardContent className="pt-4 space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="text-muted-foreground">Сегменты</span>
                    <span className="font-mono">{segs.length}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-muted-foreground">Спикеров</span>
                    <span className="font-mono">{assignments.length}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-muted-foreground">Слов</span>
                    <span className="font-mono">{segs.reduce((acc, s) => acc + s.text.split(/\s+/).length, 0)}</span>
                  </div>
                  {/* Speaker breakdown */}
                  <div className="pt-1 space-y-1.5">
                    {assignments.map((a) => {
                      const spkSegs = segs.filter(s => s.speakerId === a.speakerId);
                      const spkDur = spkSegs.reduce((acc, s) => acc + (s.endSeconds - s.startSeconds), 0);
                      const totalDur = session.durationSeconds || 1;
                      const pct = Math.round((spkDur / totalDur) * 100);
                      return (
                        <div key={a.speakerId}>
                          <div className="flex justify-between text-xs mb-0.5">
                            <span className="truncate" style={{ color: a.color }}>{a.name || a.speakerId}</span>
                            <span className="text-muted-foreground">{pct}%</span>
                          </div>
                          <div className="h-1 rounded-full bg-muted overflow-hidden">
                            <div className="h-full rounded-full transition-all" style={{ width: `${pct}%`, background: a.color }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </CardContent>
              </Card>
            )}
          </div>

          {/* Right: Transcript */}
          <div className="lg:col-span-2">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-sm font-medium flex items-center gap-2">
                <Volume2 className="w-4 h-4 text-primary" />
                Транскрипт
              </h2>
              {session.status === "done" && (
                <Badge variant="outline" className="text-xs border-emerald-500/40 text-emerald-400">
                  <CheckCircle2 className="w-3 h-3 mr-1" />
                  Завершено
                </Badge>
              )}
            </div>

            {segs.length === 0 ? (
              <div className="text-center py-12 text-muted-foreground">
                <Loader2 className="w-8 h-8 mx-auto mb-3 animate-spin opacity-40" />
                <p className="text-sm">Загрузка транскрипта...</p>
              </div>
            ) : (
              <div className="space-y-1 max-h-[600px] overflow-y-auto pr-1">
                {grouped.map((block, bi) => (
                  <div
                    key={bi}
                    className="transcript-segment fade-up"
                    style={{ "--spk-color": block.color } as any}
                    data-testid={`segment-${bi}`}
                  >
                    <div className="flex items-baseline gap-2 mb-1">
                      <span className="text-xs font-semibold" style={{ color: block.color }}>
                        {displayNameMap[block.speakerId] ?? block.name}
                      </span>
                      <span className="text-xs text-muted-foreground font-mono">
                        {formatTime(block.startSeconds)}
                      </span>
                    </div>
                    {block.lines.map((seg, si) => (
                      <p key={si} className="text-sm leading-relaxed text-foreground/90">{seg.text}</p>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
