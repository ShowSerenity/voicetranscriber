import { drizzle } from "drizzle-orm/better-sqlite3";
import Database from "better-sqlite3";
import { eq, desc } from "drizzle-orm";
import {
  speakers, sessions, segments, sessionSpeakers,
  type Speaker, type InsertSpeaker,
  type Session, type InsertSession,
  type Segment, type InsertSegment,
  type SessionSpeaker, type InsertSessionSpeaker,
} from "@shared/schema";

const sqlite = new Database("data.db");
const db = drizzle(sqlite);

// Create tables
sqlite.exec(`
  CREATE TABLE IF NOT EXISTS speakers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    embedding TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    color TEXT NOT NULL DEFAULT '#6366f1'
  );
  CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    language TEXT NOT NULL DEFAULT 'auto',
    diar_backend TEXT NOT NULL DEFAULT 'speechbrain',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    error_message TEXT,
    duration_seconds REAL
  );
  CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    speaker_id TEXT NOT NULL,
    speaker_name TEXT,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    text TEXT NOT NULL
  );
  CREATE TABLE IF NOT EXISTS session_speakers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    speaker_id TEXT NOT NULL,
    speaker_name TEXT NOT NULL,
    matched_bank_id INTEGER,
    match_score REAL,
    embedding TEXT
  );
`);

export interface IStorage {
  // Speakers (voice bank)
  getAllSpeakers(): Speaker[];
  getSpeakerById(id: number): Speaker | undefined;
  createSpeaker(data: InsertSpeaker): Speaker;
  updateSpeaker(id: number, data: Partial<InsertSpeaker>): Speaker | undefined;
  deleteSpeaker(id: number): void;

  // Sessions
  getAllSessions(): Session[];
  getSessionById(id: number): Session | undefined;
  createSession(data: InsertSession): Session;
  updateSession(id: number, data: Partial<InsertSession>): Session | undefined;

  // Segments
  getSegmentsBySession(sessionId: number): Segment[];
  createSegment(data: InsertSegment): Segment;
  createSegmentsBulk(data: InsertSegment[]): void;
  updateSegmentSpeakerName(sessionId: number, speakerId: string, speakerName: string): void;

  // Session speakers
  getSessionSpeakers(sessionId: number): SessionSpeaker[];
  createSessionSpeaker(data: InsertSessionSpeaker): SessionSpeaker;
  updateSessionSpeakerName(id: number, speakerName: string): void;
  upsertSessionSpeakers(sessionId: number, items: InsertSessionSpeaker[]): void;
}

class SqliteStorage implements IStorage {
  getAllSpeakers(): Speaker[] {
    return db.select().from(speakers).orderBy(desc(speakers.id)).all();
  }

  getSpeakerById(id: number): Speaker | undefined {
    return db.select().from(speakers).where(eq(speakers.id, id)).get();
  }

  createSpeaker(data: InsertSpeaker): Speaker {
    return db.insert(speakers).values(data).returning().get();
  }

  updateSpeaker(id: number, data: Partial<InsertSpeaker>): Speaker | undefined {
    return db.update(speakers).set(data).where(eq(speakers.id, id)).returning().get();
  }

  deleteSpeaker(id: number): void {
    db.delete(speakers).where(eq(speakers.id, id)).run();
  }

  getAllSessions(): Session[] {
    return db.select().from(sessions).orderBy(desc(sessions.id)).all();
  }

  getSessionById(id: number): Session | undefined {
    return db.select().from(sessions).where(eq(sessions.id, id)).get();
  }

  createSession(data: InsertSession): Session {
    return db.insert(sessions).values(data).returning().get();
  }

  updateSession(id: number, data: Partial<InsertSession>): Session | undefined {
    return db.update(sessions).set(data).where(eq(sessions.id, id)).returning().get();
  }

  getSegmentsBySession(sessionId: number): Segment[] {
    return db.select().from(segments).where(eq(segments.sessionId, sessionId)).all();
  }

  createSegment(data: InsertSegment): Segment {
    return db.insert(segments).values(data).returning().get();
  }

  createSegmentsBulk(data: InsertSegment[]): void {
    if (!data.length) return;
    const insert = db.insert(segments).values(data).run();
    return;
  }

  updateSegmentSpeakerName(sessionId: number, speakerId: string, speakerName: string): void {
    sqlite.prepare(
      `UPDATE segments SET speaker_name = ? WHERE session_id = ? AND speaker_id = ?`
    ).run(speakerName, sessionId, speakerId);
  }

  getSessionSpeakers(sessionId: number): SessionSpeaker[] {
    return db.select().from(sessionSpeakers).where(eq(sessionSpeakers.sessionId, sessionId)).all();
  }

  createSessionSpeaker(data: InsertSessionSpeaker): SessionSpeaker {
    return db.insert(sessionSpeakers).values(data).returning().get();
  }

  updateSessionSpeakerName(id: number, speakerName: string): void {
    db.update(sessionSpeakers).set({ speakerName }).where(eq(sessionSpeakers.id, id)).run();
  }

  upsertSessionSpeakers(sessionId: number, items: InsertSessionSpeaker[]): void {
    // Delete old, insert new
    sqlite.prepare(`DELETE FROM session_speakers WHERE session_id = ?`).run(sessionId);
    for (const item of items) {
      db.insert(sessionSpeakers).values(item).run();
    }
  }
}

export const storage = new SqliteStorage();
