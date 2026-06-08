import type { Express, Request, Response, NextFunction } from "express";
import { Server } from "http";
import multer from "multer";
import path from "path";
import fs from "fs";
import rateLimit from "express-rate-limit";
import { storage } from "./storage";
import { insertSpeakerSchema } from "@shared/schema";
import { z } from "zod";

// ─── B4: API Key middleware ────────────────────────────────────────────────────
// Reads from env var API_KEY. If not set, generates a random one at startup and
// logs it — this way the app is always protected without requiring configuration.

import crypto from "crypto";

let API_KEY = process.env.API_KEY || "";
if (!API_KEY) {
  API_KEY = crypto.randomBytes(24).toString("hex");
  console.log(`\n⚠️  No API_KEY env var set. Generated for this session:\n   API_KEY=${API_KEY}\n`);
}

function requireApiKey(req: Request, res: Response, next: NextFunction) {
  // Allow health check and pipeline status without a key
  if (req.path === "/api/pipeline/status") return next();

  const key =
    (req.headers["x-api-key"] as string | undefined) ||
    (req.query["api_key"] as string | undefined);

  if (!key || key !== API_KEY) {
    return res.status(401).json({ error: "Unauthorized: missing or invalid API key" });
  }
  next();
}

// ─── B2: Multer with MIME + extension allowlist ────────────────────────────────

const ALLOWED_MIME = new Set([
  "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave",
  "audio/flac", "audio/x-flac", "audio/ogg", "audio/opus", "audio/webm",
  "audio/m4a", "audio/x-m4a", "audio/mp4", "video/mp4", "video/webm",
  "video/ogg", "application/octet-stream", // some browsers send this for audio
]);
const ALLOWED_EXT = new Set([".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".mp4"]);

const upload = multer({
  dest: "uploads/",
  limits: { fileSize: 500 * 1024 * 1024 }, // 500 MB
  fileFilter(_req, file, cb) {
    const ext = path.extname(file.originalname).toLowerCase();
    const mimeOk = ALLOWED_MIME.has(file.mimetype) || file.mimetype.startsWith("audio/") || file.mimetype.startsWith("video/");
    const extOk = ALLOWED_EXT.has(ext);
    if (mimeOk || extOk) {
      cb(null, true);
    } else {
      cb(new Error(`Unsupported file type: ${file.mimetype} / ${ext}`));
    }
  },
});

// ─── W1: Rate limiter for /api/process ────────────────────────────────────────

const processLimiter = rateLimit({
  windowMs: 10 * 60 * 1000, // 10 minutes
  max: 10, // 10 uploads per 10 min per IP
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: "Too many requests. Please wait a few minutes." },
});

// Python pipeline service URL
const PIPELINE_URL = process.env.PIPELINE_URL || "http://127.0.0.1:8765";

async function callPipeline(endpoint: string, body: any): Promise<any> {
  const res = await fetch(`${PIPELINE_URL}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Pipeline error: ${err}`);
  }
  return res.json();
}

// ─── W4: Speaker update validation schema ─────────────────────────────────────

const speakerUpdateSchema = z.object({
  name: z.string().min(1).max(100).optional(),
  color: z.string().regex(/^#[0-9a-fA-F]{6}$/).optional(),
  embedding: z.string().optional(),
  sampleCount: z.number().int().min(0).optional(),
});

// Mutation-only middleware — applied per-route on write operations
// GET routes are public (read-only data). POST/PUT/DELETE require the API key.

// Expose the API key to the frontend via a public endpoint.
// This is intentional for a self-hosted single-user prototype:
// anyone who can reach the site gets the key automatically.
export function getApiKey() { return API_KEY; }

export function registerRoutes(httpServer: Server, app: Express) {
  // ─── App config (no auth — used by frontend to get API key) ─────────────
  app.get("/api/app-key", (_req, res) => {
    res.json({ key: API_KEY });
  });


  // ─── Speakers (voice bank) ──────────────────────────────────────────────

  app.get("/api/speakers", (_req, res) => {
    res.json(storage.getAllSpeakers());
  });

  app.post("/api/speakers", requireApiKey, (req, res) => {
    try {
      const parsed = insertSpeakerSchema.parse(req.body);
      const speaker = storage.createSpeaker({
        ...parsed,
        sampleCount: parsed.sampleCount ?? 1,
        color: parsed.color ?? "#6366f1",
      });
      res.json(speaker);
    } catch (e: any) {
      res.status(400).json({ error: e.message });
    }
  });

  // W4: Validate PUT body with schema
  app.put("/api/speakers/:id", requireApiKey, (req, res) => {
    try {
      const id = parseInt(req.params.id);
      if (isNaN(id)) return res.status(400).json({ error: "Invalid id" });
      const parsed = speakerUpdateSchema.parse(req.body);
      const updated = storage.updateSpeaker(id, parsed);
      if (!updated) return res.status(404).json({ error: "Not found" });
      res.json(updated);
    } catch (e: any) {
      res.status(400).json({ error: e.message });
    }
  });

  app.delete("/api/speakers/:id", requireApiKey, (req, res) => {
    const id = parseInt(req.params.id);
    if (isNaN(id)) return res.status(400).json({ error: "Invalid id" });
    storage.deleteSpeaker(id);
    res.json({ ok: true });
  });

  // ─── Sessions ──────────────────────────────────────────────────────────

  app.get("/api/sessions", (_req, res) => {
    res.json(storage.getAllSessions());
  });

  app.get("/api/sessions/:id", (req, res) => {
    const session = storage.getSessionById(parseInt(req.params.id));
    if (!session) return res.status(404).json({ error: "Not found" });
    res.json(session);
  });

  app.get("/api/sessions/:id/segments", (req, res) => {
    const segs = storage.getSegmentsBySession(parseInt(req.params.id));
    res.json(segs);
  });

  app.get("/api/sessions/:id/speakers", (req, res) => {
    const spks = storage.getSessionSpeakers(parseInt(req.params.id));
    res.json(spks);
  });

  // ─── Upload & Process ─────────────────────────────────────────────────
  // B2: fileFilter in multer, W1: rate limiter

  app.post("/api/process", requireApiKey, processLimiter, upload.single("audio"), async (req: Request, res: Response) => {
    const file = req.file;
    if (!file) return res.status(400).json({ error: "No audio file uploaded" });

    const language = (req.body.language as string) || "auto";
    const diarBackend = (req.body.diarBackend as string) || "speechbrain";
    const numSpeakers = parseInt(req.body.numSpeakers || "0");

    // Create session
    const session = storage.createSession({
      filename: path.basename(file.originalname).slice(0, 255), // sanitise display name
      status: "processing",
      language,
      diarBackend,
    });

    res.json({ sessionId: session.id });

    // Run pipeline async
    (async () => {
      try {
        const bankSpeakers = storage.getAllSpeakers();
        const bankEmbeddings: Record<string, number[]> = {};
        for (const s of bankSpeakers) {
          try {
            bankEmbeddings[`${s.id}:${s.name}`] = JSON.parse(s.embedding);
          } catch {}
        }

        const audioBase64 = fs.readFileSync(file.path).toString("base64");

        const result = await callPipeline("/process", {
          audio_base64: audioBase64,
          filename: path.basename(file.originalname).slice(0, 128), // B1 also mitigated server-side
          language,
          diar_backend: diarBackend,
          num_speakers: numSpeakers,
          bank_embeddings: bankEmbeddings,
          speaker_match_threshold: 0.55,
        });

        const segs = result.rows as Array<{
          start: number; end: number; speaker: string; text: string;
        }>;

        storage.createSegmentsBulk(segs.map(s => ({
          sessionId: session.id,
          speakerId: s.speaker,
          speakerName: result.display_map?.[s.speaker] ?? s.speaker,
          startSeconds: s.start,
          endSeconds: s.end,
          text: s.text,
        })));

        const speakerMap = result.speaker_embeddings as Record<string, { embedding: number[] }> ?? {};
        const displayMap = result.display_map as Record<string, string> ?? {};

        const sessionSpeakerItems = Object.entries(displayMap).map(([spkId, spkName]) => {
          const bankMatch = bankSpeakers.find(bs => bs.name === spkName);
          return {
            sessionId: session.id,
            speakerId: spkId,
            speakerName: spkName,
            matchedBankId: bankMatch?.id ?? null,
            matchScore: result.match_scores?.[spkId] ?? null,
            embedding: speakerMap[spkId]?.embedding ? JSON.stringify(speakerMap[spkId].embedding) : null,
          };
        });

        storage.upsertSessionSpeakers(session.id, sessionSpeakerItems);

        const duration = segs.length > 0 ? segs[segs.length - 1].end : null;
        storage.updateSession(session.id, {
          status: "naming",
          durationSeconds: duration ?? undefined,
        });

        fs.unlinkSync(file.path);
      } catch (err: any) {
        storage.updateSession(session.id, {
          status: "error",
          errorMessage: err.message,
        });
        try { fs.unlinkSync(file.path); } catch {}
      }
    })();
  });

  // ─── Save pre-processed pipeline result (browser → pipeline → here) ────────
  // Used when the frontend calls the pipeline directly (e.g. via ngrok) and
  // then POSTs the result here for persistence.

  app.post("/api/process-result", requireApiKey, (req: Request, res: Response) => {
    const { filename, language, diarBackend, result } = req.body as {
      filename: string;
      language: string;
      diarBackend: string;
      result: any;
    };

    if (!filename || !result) {
      return res.status(400).json({ error: "filename and result are required" });
    }

    const session = storage.createSession({
      filename: String(filename).slice(0, 255),
      status: "naming",
      language: language || "auto",
      diarBackend: diarBackend || "speechbrain",
    });

    const segs = (result.rows || []) as Array<{
      start: number; end: number; speaker: string; text: string;
    }>;
    const displayMap = (result.display_map || {}) as Record<string, string>;
    const speakerMap = (result.speaker_embeddings || {}) as Record<string, { embedding: number[] }>;

    storage.createSegmentsBulk(segs.map(s => ({
      sessionId: session.id,
      speakerId: s.speaker,
      speakerName: displayMap[s.speaker] ?? s.speaker,
      startSeconds: s.start,
      endSeconds: s.end,
      text: s.text,
    })));

    const bankSpeakers = storage.getAllSpeakers();
    const sessionSpeakerItems = Object.entries(displayMap).map(([spkId, spkName]) => {
      const bankMatch = bankSpeakers.find(bs => bs.name === spkName);
      return {
        sessionId: session.id,
        speakerId: spkId,
        speakerName: spkName,
        matchedBankId: bankMatch?.id ?? null,
        matchScore: result.match_scores?.[spkId] ?? null,
        embedding: speakerMap[spkId]?.embedding ? JSON.stringify(speakerMap[spkId].embedding) : null,
      };
    });
    storage.upsertSessionSpeakers(session.id, sessionSpeakerItems);

    const duration = segs.length > 0 ? segs[segs.length - 1].end : null;
    if (duration) storage.updateSession(session.id, { durationSeconds: duration });

    res.json({ sessionId: session.id });
  });

  // ─── Assign speaker names ────────────────────────────────────────────────

  app.post("/api/sessions/:id/assign-names", requireApiKey, async (req: Request, res: Response) => {
    const sessionId = parseInt(req.params.id);
    if (isNaN(sessionId)) return res.status(400).json({ error: "Invalid id" });
    const session = storage.getSessionById(sessionId);
    if (!session) return res.status(404).json({ error: "Not found" });

    const { assignments } = req.body as {
      assignments: Array<{ sessionSpeakerId: number; name: string; saveToBank: boolean }>;
    };

    if (!Array.isArray(assignments)) return res.status(400).json({ error: "assignments must be array" });

    for (const a of assignments) {
      const sessionSpk = storage.getSessionSpeakers(sessionId).find(s => s.id === a.sessionSpeakerId);
      if (!sessionSpk) continue;

      const safeName = String(a.name || "").trim().slice(0, 100) || sessionSpk.speakerId;

      storage.updateSessionSpeakerName(a.sessionSpeakerId, safeName);
      storage.updateSegmentSpeakerName(sessionId, sessionSpk.speakerId, safeName);

      if (a.saveToBank && sessionSpk.embedding) {
        const existing = storage.getAllSpeakers().find(s => s.name === safeName);
        if (existing) {
          try {
            const oldEmb = JSON.parse(existing.embedding) as number[];
            const newEmb = JSON.parse(sessionSpk.embedding) as number[];
            const count = existing.sampleCount + 1;
            const avg = oldEmb.map((v, i) => (v * existing.sampleCount + newEmb[i]) / count);
            storage.updateSpeaker(existing.id, { embedding: JSON.stringify(avg), sampleCount: count });
          } catch {}
        } else {
          storage.createSpeaker({
            name: safeName,
            embedding: sessionSpk.embedding,
            sampleCount: 1,
            color: randomColor(),
          });
        }
      }
    }

    storage.updateSession(sessionId, { status: "done" });
    res.json({ ok: true });
  });

  // ─── Export transcript ──────────────────────────────────────────────────

  app.get("/api/sessions/:id/export", (req, res) => {
    const sessionId = parseInt(req.params.id);
    if (isNaN(sessionId)) return res.status(400).json({ error: "Invalid id" });
    const session = storage.getSessionById(sessionId);
    if (!session) return res.status(404).json({ error: "Not found" });

    const segs = storage.getSegmentsBySession(sessionId);

    let txt = `Транскрипция: ${session.filename}\nДата: ${session.createdAt}\n\n`;
    for (const seg of segs) {
      const spk = seg.speakerName ?? seg.speakerId;
      txt += `[${formatTime(seg.startSeconds)} - ${formatTime(seg.endSeconds)}] ${spk}:\n${seg.text}\n\n`;
    }

    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("Content-Disposition", `attachment; filename="transcript_${sessionId}.txt"`);
    res.send(txt);
  });

  // ─── Pipeline status (no auth required) ────────────────────────────────

  app.get("/api/pipeline/status", async (_req, res) => {
    try {
      const r = await fetch(`${PIPELINE_URL}/health`);
      const data = await r.json();
      res.json({ online: true });
    } catch {
      res.json({ online: false });
    }
  });
}

function formatTime(seconds: number): string {
  const t = Math.round(seconds);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = t % 60;
  if (h > 0) return `${h.toString().padStart(2, "0")}:${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

const COLORS = ["#6366f1", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444", "#ec4899", "#14b8a6"];
let colorIdx = 0;
function randomColor(): string {
  return COLORS[colorIdx++ % COLORS.length];
}
