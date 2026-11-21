export interface Point {
  x: number;
  y: number;
}

export interface MatchSummary {
  id: string;
  date: string | null;
  homeTeam: string;
  awayTeam: string;
  homeShortName: string;
  awayShortName: string;
  trackingAvailable: boolean;
  pitchAvailable: boolean;
  timelineStartMs: number | null;
  timelineEndMs: number | null;
}

export interface RosterPlayer {
  jersey: string;
  name: string;
  position: string | null;
  started: boolean;
}

export interface Team {
  side: "home" | "away";
  id: string;
  name: string;
  shortName: string;
  kitColor: string | null;
  kitTextColor: string | null;
  players: RosterPlayer[];
}

export interface MatchDetail {
  id: string;
  date: string | null;
  stadium: string | null;
  teams: [Team, Team];
  pitch: { length: number; width: number };
  homeTeamStartLeft: boolean | null;
  timelineStartMs: number | null;
  timelineEndMs: number | null;
  trackingAvailable: boolean;
  eventsAvailable: boolean;
}

export interface TrackingPlayer {
  jersey: string;
  name: string;
  position: Point | null;
  visibility: string | null;
  playerId: number;
  cameraEntryTimeMs: number | null;
}

export interface TrackingFrame {
  frameIndex: number;
  timeMs: number;
  frameNum: number | null;
  period: number | null;
  periodElapsedTime: number | null;
  periodGameClockTime: number | null;
  homePlayers: TrackingPlayer[];
  awayPlayers: TrackingPlayer[];
  ball: Point | null;
  ballDirection: Point | null;
}

export interface MatchEvent {
  timeMs: number;
  period: number | null;
  label: string;
  team: string | null;
  player: string | null;
}

export interface FrameBatch {
  matchId: string;
  frames: TrackingFrame[];
  nextTimeMs: number | null;
  nextIndex: number | null;
  eof: boolean;
}
