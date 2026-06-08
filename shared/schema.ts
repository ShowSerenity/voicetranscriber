import { sqliteTable, text, integer, real } from "drizzle-orm/sqlite-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod";

// Speakers stored in voice bank
export const speakers = sqliteTable("speakers", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  name: text("name").notNull(),
  embedding: text("embedding").notNull(), // JSON array of floats
  sampleCount: integer("sample_count").notNull().default(0),
  createdAt: text("created_at").notNull().default(new Date().toISOString()),
  color: text("color").notNull().default("#6366f1"),
});

export const insertSpeakerSchema = createInsertSchema(speakers).omit({ id: true, createdAt: true });
export type InsertSpeaker = z.infer<typeof insertSpeakerSchema>;
export type Speaker = typeof speakers.$inferSelect;

// Transcription sessions (jobs)
export const sessions = sqliteTable("sessions", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  filename: text("filename").notNull(),
  status: text("status").notNull().default("pending"), // pending | processing | naming | done | error
  language: text("language").notNull().default("auto"),
  diarBackend: text("diar_backend").notNull().default("speechbrain"),
  createdAt: text("created_at").notNull().default(new Date().toISOString()),
  errorMessage: text("error_message"),
  durationSeconds: real("duration_seconds"),
});

export const insertSessionSchema = createInsertSchema(sessions).omit({ id: true, createdAt: true });
export type InsertSession = z.infer<typeof insertSessionSchema>;
export type Session = typeof sessions.$inferSelect;

// Transcript segments (individual speaker turns)
export const segments = sqliteTable("segments", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  sessionId: integer("session_id").notNull(),
  speakerId: text("speaker_id").notNull(), // e.g. "SPEAKER_00"
  speakerName: text("speaker_name"), // resolved name (from bank or manual input)
  startSeconds: real("start_seconds").notNull(),
  endSeconds: real("end_seconds").notNull(),
  text: text("text").notNull(),
});

export const insertSegmentSchema = createInsertSchema(segments).omit({ id: true });
export type InsertSegment = z.infer<typeof insertSegmentSchema>;
export type Segment = typeof segments.$inferSelect;

// Speaker identification results per session
export const sessionSpeakers = sqliteTable("session_speakers", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  sessionId: integer("session_id").notNull(),
  speakerId: text("speaker_id").notNull(), // e.g. "SPEAKER_00"
  speakerName: text("speaker_name").notNull(),
  matchedBankId: integer("matched_bank_id"), // null if unknown
  matchScore: real("match_score"),
  embedding: text("embedding"), // JSON — from this session
});

export const insertSessionSpeakerSchema = createInsertSchema(sessionSpeakers).omit({ id: true });
export type InsertSessionSpeaker = z.infer<typeof insertSessionSpeakerSchema>;
export type SessionSpeaker = typeof sessionSpeakers.$inferSelect;
