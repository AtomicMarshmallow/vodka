//! The launcher's DualSense settings, for a DualSense on SDL. With none set,
//! everything is as the PS5 build's defaults. Read once.
//!
//! - Trigger strength (`LARP_DS_TRIGGER_STRENGTH`: `strong`, `medium`,
//!   `weak` or `off`; the launcher's Trigger Strength), and off with
//!   `LARP_DS_TRIGGERS=0` (its Adaptive Triggers switch): each trigger effect
//!   the title builds, scaled as the HID reader scales it
//!   (`super::super::ps5_trigger::scale_encoded`). Where an effect takes
//!   place does not change, only how hard it pushes back; off sends none.
//!   The PS5 build always asks for its full effects: the PS5's own Trigger
//!   Effect Intensity is a system setting the title never sees.
//! - The haptics alone off: `LARP_DS_HAPTICS=0` (the launcher's DualSense
//!   Haptics switch).
//! - The light bar (`LARP_DS_LIGHTBAR`): unset or `dynamic`, the title's, as
//!   on the PS5; `off` or a colour (as the HID reader reads it), held
//!   whatever the title sets.

use std::fmt;
use std::sync::LazyLock;

use super::super::playstation;
use super::super::ps5_trigger::{self, Intensity};

/// The light bar: the title's, or one colour held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lightbar {
    Title,
    Held([u8; 3]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    pub(super) triggers: Intensity,
    pub(super) haptics: bool,
    pub(super) lightbar: Lightbar,
}

impl Settings {
    /// The PS5 build's defaults: all of it, at full strength.
    #[cfg(test)]
    const PS5: Settings = Settings {
        triggers: Intensity::Strong,
        haptics: true,
        lightbar: Lightbar::Title,
    };

    fn from_env() -> Self {
        let off = |name: &str| {
            std::env::var(name).is_ok_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "no"
                )
            })
        };
        let triggers = if off("LARP_DS_TRIGGERS") {
            Intensity::Off
        } else {
            playstation::trigger_intensity()
        };
        let lightbar = match std::env::var("LARP_DS_LIGHTBAR") {
            Ok(v) if !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("dynamic") => {
                match playstation::parse_lightbar_color(&v) {
                    Some(colour) => Lightbar::Held(colour),
                    None => {
                        tracing::warn!(
                            "LARP_DS_LIGHTBAR: {v:?} is not a light bar colour; the title's is used"
                        );
                        Lightbar::Title
                    }
                }
            }
            _ => Lightbar::Title,
        };
        Settings {
            triggers,
            haptics: !off("LARP_DS_HAPTICS"),
            lightbar,
        }
    }

    /// The trigger effects and light bar to send for what the title asked.
    pub(super) fn title(&self, mut title: super::Title) -> super::Title {
        title.left = ps5_trigger::scale_encoded(title.left, self.triggers);
        title.right = ps5_trigger::scale_encoded(title.right, self.triggers);
        if let Lightbar::Held(colour) = self.lightbar {
            title.lightbar = Some(colour);
        }
        title
    }

}

impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "trigger strength {}, haptics {}, light bar ",
            self.triggers.name(),
            if self.haptics { "on" } else { "off" },
        )?;
        match self.lightbar {
            Lightbar::Title => write!(f, "the title's"),
            Lightbar::Held([r, g, b]) => write!(f, "held at #{r:02x}{g:02x}{b:02x}"),
        }
    }
}

static SETTINGS: LazyLock<Settings> = LazyLock::new(Settings::from_env);

/// The settings this run has.
pub(super) fn get() -> Settings {
    *SETTINGS
}

#[cfg(test)]
mod tests {
    use super::super::Title;
    use super::*;

    /// A full-strength Feedback on L2 (every zone) and Weapon on R2.
    const TITLE: Title = Title {
        left: [0x21, 0xff, 0x03, 0xff, 0xff, 0xff, 0x3f, 0, 0, 0, 0],
        right: [0x25, 0x44, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0],
        lightbar: Some([1, 2, 3]),
    };

    #[test]
    fn the_ps5_defaults_change_nothing() {
        let s = Settings::PS5;
        assert_eq!(s.title(TITLE), TITLE);
        assert!(s.haptics);
    }

    #[test]
    fn trigger_strength_scales_force_only() {
        let weak = Settings {
            triggers: Intensity::Weak,
            ..Settings::PS5
        }
        .title(TITLE);
        // Same mode and zones; force 8 of 8 becomes 3 (stored as force - 1).
        assert_eq!(weak.left[..3], TITLE.left[..3]);
        assert_eq!(weak.left[3] & 7, 2);
        assert_eq!(weak.right[..3], TITLE.right[..3]);
        assert_eq!(weak.right[3], 2);
        assert_eq!(weak.lightbar, TITLE.lightbar);
        let medium = Settings {
            triggers: Intensity::Medium,
            ..Settings::PS5
        }
        .title(TITLE);
        assert_eq!(medium.right[3], 4);
        let off = Settings {
            triggers: Intensity::Off,
            ..Settings::PS5
        }
        .title(TITLE);
        assert_eq!((off.left, off.right), ([0; 11], [0; 11]));
        // No effect stays none.
        let none = Title {
            left: [0; 11],
            ..TITLE
        };
        let weak = Settings {
            triggers: Intensity::Weak,
            ..Settings::PS5
        }
        .title(none);
        assert_eq!(weak.left, [0; 11]);
    }

    #[test]
    fn a_held_light_bar_wins() {
        let held = Settings {
            lightbar: Lightbar::Held([0, 0, 0]),
            ..Settings::PS5
        };
        assert_eq!(held.title(TITLE).lightbar, Some([0, 0, 0]));
        assert_eq!(
            held.title(Title {
                lightbar: None,
                ..TITLE
            })
            .lightbar,
            Some([0, 0, 0])
        );
    }

    #[test]
    fn settings_read_as_a_line() {
        assert_eq!(
            Settings::PS5.to_string(),
            "trigger strength strong, haptics on, light bar the title's"
        );
        let s = Settings {
            triggers: Intensity::Off,
            haptics: false,
            lightbar: Lightbar::Held([0xff, 0x80, 0]),
            ..Settings::PS5
        };
        assert_eq!(
            s.to_string(),
            "trigger strength off, haptics off, light bar held at #ff8000"
        );
    }
}
