//! Game Lock state machine: prevents model reload loops while games or 3D apps are active,
//! supports release cooldowns (launcher -> anti-cheat -> game guard), and manual lock with optional TTL.

use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use serde::Serialize;

const DEFAULT_RETRY_AFTER_SEC: u64 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GameLockMode {
    None,
    Auto,
    Manual,
}

impl GameLockMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Auto => "auto",
            Self::Manual => "manual",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub enum GameLockState {
    #[default]
    Unlocked,
    AutoLocked {
        triggers: Vec<String>,
        since: DateTime<Utc>,
        cooldown_until: Option<Instant>,
    },
    ManualLocked {
        reason: Option<String>,
        since: DateTime<Utc>,
        expires_at: Option<Instant>,
    },
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GameLockStatus {
    pub locked: bool,
    pub mode: GameLockMode,
    pub reasons: Vec<String>,
    pub cooldown_remaining_sec: Option<u64>,
    pub expires_in_sec: Option<u64>,
}

impl GameLockStatus {
    pub const fn state_label(&self) -> &'static str {
        match (self.locked, self.mode) {
            (true, GameLockMode::Auto) => "auto_locked",
            (true, GameLockMode::Manual) => "manual_locked",
            _ => "unlocked",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBlockInfo {
    pub mode: GameLockMode,
    pub reasons: Vec<String>,
    pub retry_after_sec: u64,
}

impl LockBlockInfo {
    pub fn message(&self) -> String {
        let who = match self.mode {
            GameLockMode::Auto => "game/3D app",
            GameLockMode::Manual => "user",
            GameLockMode::None => "unknown",
        };
        if self.reasons.is_empty() {
            format!("GPU is locked by {who}")
        } else {
            format!("GPU is locked by {who} ({})", self.reasons.join(", "))
        }
    }
}

pub fn remaining_sec_ceil(target: Instant, now: Instant) -> Option<u64> {
    if now >= target {
        return None;
    }
    let rem = target.duration_since(now);
    let secs = rem.as_secs();
    let rounded = if rem.subsec_nanos() > 0 {
        secs.saturating_add(1)
    } else {
        secs
    };
    Some(rounded.max(1))
}

impl GameLockState {
    pub fn is_expired_at(&self, now: Instant) -> bool {
        match self {
            Self::Unlocked => false,
            Self::AutoLocked {
                cooldown_until: Some(t),
                ..
            } => now >= *t,
            Self::AutoLocked {
                cooldown_until: None,
                ..
            } => false,
            Self::ManualLocked {
                expires_at: Some(t),
                ..
            } => now >= *t,
            Self::ManualLocked {
                expires_at: None, ..
            } => false,
        }
    }

    pub fn is_manual_active_at(&self, now: Instant) -> bool {
        matches!(self, Self::ManualLocked { .. }) && !self.is_expired_at(now)
    }

    pub fn status_at(&self, now: Instant) -> GameLockStatus {
        match self {
            Self::Unlocked => GameLockStatus {
                locked: false,
                mode: GameLockMode::None,
                reasons: Vec::new(),
                cooldown_remaining_sec: None,
                expires_in_sec: None,
            },
            Self::AutoLocked {
                triggers,
                cooldown_until,
                ..
            } => {
                if let Some(t) = cooldown_until {
                    let Some(rem) = remaining_sec_ceil(*t, now) else {
                        return GameLockStatus {
                            locked: false,
                            mode: GameLockMode::None,
                            reasons: Vec::new(),
                            cooldown_remaining_sec: None,
                            expires_in_sec: None,
                        };
                    };
                    return GameLockStatus {
                        locked: true,
                        mode: GameLockMode::Auto,
                        reasons: triggers.clone(),
                        cooldown_remaining_sec: Some(rem),
                        expires_in_sec: None,
                    };
                }
                GameLockStatus {
                    locked: true,
                    mode: GameLockMode::Auto,
                    reasons: triggers.clone(),
                    cooldown_remaining_sec: None,
                    expires_in_sec: None,
                }
            }
            Self::ManualLocked {
                reason, expires_at, ..
            } => {
                let expires_in_sec = match expires_at {
                    Some(t) => match remaining_sec_ceil(*t, now) {
                        Some(rem) => Some(rem),
                        None => {
                            return GameLockStatus {
                                locked: false,
                                mode: GameLockMode::None,
                                reasons: Vec::new(),
                                cooldown_remaining_sec: None,
                                expires_in_sec: None,
                            };
                        }
                    },
                    None => None,
                };
                GameLockStatus {
                    locked: true,
                    mode: GameLockMode::Manual,
                    reasons: reason.iter().cloned().collect(),
                    cooldown_remaining_sec: None,
                    expires_in_sec,
                }
            }
        }
    }

    /// Checks whether a model acquire request is allowed under the current lock state.
    /// `X-Force-Load: true` bypasses `AutoLocked` only when `allow_force_header == true`,
    /// and never bypasses `ManualLocked`.
    pub fn check_acquire(
        &self,
        now: Instant,
        force_load: bool,
        allow_force_header: bool,
    ) -> Result<(), LockBlockInfo> {
        let status = self.status_at(now);
        if !status.locked {
            return Ok(());
        }
        match status.mode {
            GameLockMode::None => Ok(()),
            GameLockMode::Auto => {
                if force_load && allow_force_header {
                    return Ok(());
                }
                let retry_after_sec = status
                    .cooldown_remaining_sec
                    .unwrap_or(DEFAULT_RETRY_AFTER_SEC)
                    .max(1);
                Err(LockBlockInfo {
                    mode: GameLockMode::Auto,
                    reasons: status.reasons,
                    retry_after_sec,
                })
            }
            GameLockMode::Manual => {
                let retry_after_sec = status
                    .expires_in_sec
                    .unwrap_or(DEFAULT_RETRY_AFTER_SEC)
                    .max(1);
                Err(LockBlockInfo {
                    mode: GameLockMode::Manual,
                    reasons: status.reasons,
                    retry_after_sec,
                })
            }
        }
    }

    /// Transitions into `AutoLocked` (or refreshes triggers and resets `cooldown_until = None`).
    /// Returns `true` if this call entered `AutoLocked` from a non-auto-locked state.
    pub fn enter_auto_lock(&mut self, triggers: Vec<String>) -> bool {
        let now_utc = Utc::now();
        match self {
            Self::AutoLocked {
                triggers: existing,
                cooldown_until,
                ..
            } => {
                *existing = triggers;
                *cooldown_until = None;
                false
            }
            Self::Unlocked | Self::ManualLocked { .. } => {
                *self = Self::AutoLocked {
                    triggers,
                    since: now_utc,
                    cooldown_until: None,
                };
                true
            }
        }
    }

    /// Called on a clean tick (no active conflicts). Starts cooldown or unlocks once expired.
    /// Returns `true` if the state transitioned to `Unlocked`.
    pub fn on_conflicts_cleared(&mut self, now: Instant, cooldown: Duration) -> bool {
        match self {
            Self::AutoLocked { cooldown_until, .. } => match cooldown_until {
                None => {
                    if cooldown.is_zero() {
                        *self = Self::Unlocked;
                        true
                    } else {
                        *cooldown_until = Some(now + cooldown);
                        false
                    }
                }
                Some(target) => {
                    if now >= *target {
                        *self = Self::Unlocked;
                        true
                    } else {
                        false
                    }
                }
            },
            Self::ManualLocked {
                expires_at: Some(t),
                ..
            } if now >= *t => {
                *self = Self::Unlocked;
                true
            }
            Self::Unlocked | Self::ManualLocked { .. } => false,
        }
    }

    /// Enters `ManualLocked` with an optional duration in minutes and optional reason.
    pub fn enter_manual_lock(
        &mut self,
        minutes: Option<u64>,
        reason: Option<String>,
        now: Instant,
    ) {
        let clean_reason = reason
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty());
        let expires_at = minutes
            .filter(|&m| m > 0)
            .map(|m| now + Duration::from_secs(m.saturating_mul(60)));
        *self = Self::ManualLocked {
            reason: clean_reason,
            since: Utc::now(),
            expires_at,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_lock_cooldown_lifecycle_and_reset() {
        let mut st = GameLockState::Unlocked;
        let t0 = Instant::now();

        assert!(st.enter_auto_lock(vec!["game.exe".into()]));
        let s1 = st.status_at(t0);
        assert!(s1.locked);
        assert_eq!(s1.mode, GameLockMode::Auto);
        assert_eq!(s1.reasons, vec!["game.exe"]);
        assert_eq!(s1.cooldown_remaining_sec, None);

        // Start 15s cooldown when game exits.
        assert!(!st.on_conflicts_cleared(t0, Duration::from_secs(15)));
        let s2 = st.status_at(t0 + Duration::from_secs(5));
        assert!(s2.locked);
        assert_eq!(s2.cooldown_remaining_sec, Some(10));

        // Game restarts mid-cooldown -> resets cooldown_until to None.
        assert!(!st.enter_auto_lock(vec!["game.exe".into()]));
        let s3 = st.status_at(t0 + Duration::from_secs(6));
        assert!(s3.locked);
        assert_eq!(s3.cooldown_remaining_sec, None);

        // Clear again -> new 15s cooldown starts.
        let t1 = t0 + Duration::from_secs(10);
        assert!(!st.on_conflicts_cleared(t1, Duration::from_secs(15)));
        assert!(!st.on_conflicts_cleared(t1 + Duration::from_secs(14), Duration::from_secs(15)));
        assert!(st.on_conflicts_cleared(t1 + Duration::from_secs(15), Duration::from_secs(15)));
        let s4 = st.status_at(t1 + Duration::from_secs(15));
        assert!(!s4.locked);
        assert_eq!(s4.mode, GameLockMode::None);
    }

    #[test]
    fn force_load_bypasses_only_auto_lock_when_allowed() {
        let now = Instant::now();
        let mut auto = GameLockState::Unlocked;
        auto.enter_auto_lock(vec!["game.exe".into()]);

        assert!(auto.check_acquire(now, false, true).is_err());
        assert!(auto.check_acquire(now, true, true).is_ok());
        assert!(auto.check_acquire(now, true, false).is_err());

        let mut manual = GameLockState::Unlocked;
        manual.enter_manual_lock(Some(10), Some("Gaming".into()), now);
        let err = manual.check_acquire(now, true, true).unwrap_err();
        assert_eq!(err.mode, GameLockMode::Manual);
        assert_eq!(err.reasons, vec!["Gaming"]);
        assert_eq!(err.retry_after_sec, 600);

        // After TTL expires, acquire succeeds.
        assert!(manual
            .check_acquire(now + Duration::from_secs(601), false, true)
            .is_ok());
    }
}
