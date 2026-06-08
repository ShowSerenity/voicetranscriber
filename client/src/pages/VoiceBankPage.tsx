import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Plus, Trash2, Edit2, Check, X, Database,
  User, Mic2, AudioLines, Calendar
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel,
  AlertDialogContent, AlertDialogDescription, AlertDialogFooter,
  AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { useToast } from "@/hooks/use-toast";
import { apiRequest } from "@/lib/queryClient";
import type { Speaker } from "@shared/schema";

const SPEAKER_COLORS = [
  "#7c5de8", "#06b6d4", "#10b981", "#f59e0b",
  "#ef4444", "#ec4899", "#14b8a6", "#a855f7"
];

function SpeakerAvatar({ name, color }: { name: string; color: string }) {
  const initials = name.split(/\s+/).map(w => w[0]).join("").toUpperCase().slice(0, 2);
  return (
    <div
      className="w-10 h-10 rounded-full flex items-center justify-center text-sm font-bold text-white shrink-0"
      style={{ background: color }}
    >
      {initials || <User className="w-4 h-4" />}
    </div>
  );
}

function WaveformBars({ color }: { color: string }) {
  const heights = [4, 8, 12, 6, 10, 14, 8, 5, 11, 7];
  return (
    <div className="flex items-end gap-0.5 h-5 opacity-60">
      {heights.map((h, i) => (
        <div key={i} className="w-1 rounded-sm" style={{ height: `${h}px`, background: color }} />
      ))}
    </div>
  );
}

interface EditingState {
  id: number;
  name: string;
}

export default function VoiceBankPage() {
  const { toast } = useToast();
  const qc = useQueryClient();
  const [editing, setEditing] = useState<EditingState | null>(null);
  const [deleteId, setDeleteId] = useState<number | null>(null);

  const { data: speakers = [], isLoading } = useQuery<Speaker[]>({
    queryKey: ["/api/speakers"],
    queryFn: () => apiRequest("GET", "/api/speakers").then(r => r.json()),
  });

  const updateMutation = useMutation({
    mutationFn: ({ id, name }: { id: number; name: string }) =>
      apiRequest("PUT", `/api/speakers/${id}`, { name }).then(r => r.json()),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["/api/speakers"] });
      setEditing(null);
      toast({ title: "Имя обновлено" });
    },
    onError: (e: any) => toast({ title: "Ошибка", description: e.message, variant: "destructive" }),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => apiRequest("DELETE", `/api/speakers/${id}`).then(r => r.json()),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["/api/speakers"] });
      setDeleteId(null);
      toast({ title: "Спикер удалён из базы" });
    },
    onError: (e: any) => toast({ title: "Ошибка", description: e.message, variant: "destructive" }),
  });

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-xl font-semibold flex items-center gap-2">
            <Database className="w-5 h-5 text-primary" />
            База голосов
          </h1>
          <p className="text-sm text-muted-foreground mt-1">
            Голоса сохраняются автоматически при назначении имён в транскрипте
          </p>
        </div>
        <Badge variant="outline" className="mt-1">
          {speakers.length} {speakers.length === 1 ? "спикер" : speakers.length < 5 ? "спикера" : "спикеров"}
        </Badge>
      </div>

      {/* Info card */}
      <Card className="border-primary/20 bg-primary/5">
        <CardContent className="pt-4 pb-4">
          <div className="flex gap-3">
            <div className="w-9 h-9 rounded-lg bg-primary/15 flex items-center justify-center shrink-0">
              <Mic2 className="w-4 h-4 text-primary" />
            </div>
            <div className="space-y-0.5">
              <p className="text-sm font-medium">Как работает распознавание</p>
              <p className="text-xs text-muted-foreground leading-relaxed">
                После транскрипции каждый спикер получает голосовой эмбеддинг (ECAPA-TDNN).
                При следующих записях система автоматически сравнивает голоса и назначает имена из базы.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Speakers grid */}
      {isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {Array(4).fill(0).map((_, i) => (
            <div key={i} className="h-24 rounded-xl bg-card animate-pulse" />
          ))}
        </div>
      ) : speakers.length === 0 ? (
        <div className="text-center py-20">
          <div className="w-16 h-16 mx-auto rounded-full bg-muted flex items-center justify-center mb-4">
            <AudioLines className="w-8 h-8 text-muted-foreground opacity-50" />
          </div>
          <p className="text-sm font-medium text-muted-foreground">База голосов пуста</p>
          <p className="text-xs text-muted-foreground mt-1">
            Транскрибируй аудио и сохрани голоса спикеров
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {speakers.map((spk, i) => {
            const color = spk.color || SPEAKER_COLORS[i % SPEAKER_COLORS.length];
            const isEditing = editing?.id === spk.id;

            return (
              <Card
                key={spk.id}
                className="group hover:border-border/80 transition-colors"
                data-testid={`card-speaker-${spk.id}`}
              >
                <CardContent className="pt-4 pb-3">
                  <div className="flex items-start gap-3">
                    <SpeakerAvatar name={spk.name} color={color} />
                    <div className="flex-1 min-w-0">
                      {isEditing ? (
                        <div className="flex items-center gap-2">
                          <Input
                            value={editing.name}
                            onChange={e => setEditing({ ...editing, name: e.target.value })}
                            onKeyDown={e => {
                              if (e.key === "Enter") updateMutation.mutate({ id: spk.id, name: editing.name });
                              if (e.key === "Escape") setEditing(null);
                            }}
                            className="h-7 text-sm flex-1"
                            autoFocus
                            data-testid={`input-edit-name-${spk.id}`}
                          />
                          <Button
                            variant="ghost" size="icon" className="h-7 w-7 text-emerald-400 hover:text-emerald-300"
                            onClick={() => updateMutation.mutate({ id: spk.id, name: editing.name })}
                            data-testid={`button-confirm-edit-${spk.id}`}
                          >
                            <Check className="w-3.5 h-3.5" />
                          </Button>
                          <Button
                            variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground"
                            onClick={() => setEditing(null)}
                          >
                            <X className="w-3.5 h-3.5" />
                          </Button>
                        </div>
                      ) : (
                        <div className="flex items-center gap-2">
                          <p className="font-medium text-sm truncate">{spk.name}</p>
                          <Button
                            variant="ghost" size="icon"
                            className="h-6 w-6 opacity-0 group-hover:opacity-100 transition-opacity shrink-0"
                            onClick={() => setEditing({ id: spk.id, name: spk.name })}
                            data-testid={`button-edit-${spk.id}`}
                          >
                            <Edit2 className="w-3 h-3" />
                          </Button>
                        </div>
                      )}
                      <WaveformBars color={color} />
                    </div>

                    {/* Actions */}
                    <div className="flex flex-col items-end gap-1 ml-auto shrink-0">
                      <AlertDialog>
                        <AlertDialogTrigger asChild>
                          <Button
                            variant="ghost" size="icon"
                            className="h-7 w-7 text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100 transition-opacity"
                            data-testid={`button-delete-${spk.id}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </Button>
                        </AlertDialogTrigger>
                        <AlertDialogContent>
                          <AlertDialogHeader>
                            <AlertDialogTitle>Удалить спикера?</AlertDialogTitle>
                            <AlertDialogDescription>
                              Голос «{spk.name}» будет удалён из базы. Его больше не будут распознавать в новых записях.
                            </AlertDialogDescription>
                          </AlertDialogHeader>
                          <AlertDialogFooter>
                            <AlertDialogCancel>Отмена</AlertDialogCancel>
                            <AlertDialogAction
                              onClick={() => deleteMutation.mutate(spk.id)}
                              className="bg-destructive hover:bg-destructive/80"
                            >
                              Удалить
                            </AlertDialogAction>
                          </AlertDialogFooter>
                        </AlertDialogContent>
                      </AlertDialog>

                      <div className="text-right mt-1 space-y-0.5">
                        <Badge variant="secondary" className="text-xs h-5 px-1.5">
                          {spk.sampleCount} {spk.sampleCount === 1 ? "образец" : "образца"}
                        </Badge>
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 mt-2 pt-2 border-t border-border">
                    <Calendar className="w-3 h-3 text-muted-foreground" />
                    <span className="text-xs text-muted-foreground">
                      Добавлен {new Date(spk.createdAt).toLocaleDateString("ru")}
                    </span>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
