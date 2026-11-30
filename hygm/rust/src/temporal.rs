//! ISO 8601 dates and date-times, as both Python versions hygm supports read them.
//!
//! JSON has no date, so `date` and `datetime` values are strings (docs/contract.md,
//! 4.14). Python 3.10's `fromisoformat` is the strictest reader hygm runs on,
//! and 3.11's accepts everything it does, so this accepts exactly 3.10's
//! grammar, plus the `Z` suffix hygm itself rewrites to `+00:00`.

use std::cmp::Ordering;

/// A date-time: microseconds since 0001-01-01 in its own clock, and its UTC
/// offset in microseconds when it has one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DateTime {
    local_micros: i128,
    offset_micros: Option<i128>,
}

impl DateTime {
    /// The order of two date-times; None when one is naive and the other zoned, which Python can't compare.
    pub(crate) fn cmp(self, other: DateTime) -> Option<Ordering> {
        match (self.offset_micros, other.offset_micros) {
            (None, None) => Some(self.local_micros.cmp(&other.local_micros)),
            (Some(a), Some(b)) => Some((self.local_micros - a).cmp(&(other.local_micros - b))),
            _ => None,
        }
    }
}

/// Days since 0001-01-01 of an ISO 8601 `YYYY-MM-DD` date.
pub(crate) fn parse_date(text: &str) -> Result<i64, String> {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(format!("Invalid isoformat string: {text:?}"));
    }
    let year = digits(&bytes[0..4]).ok_or_else(|| format!("Invalid isoformat string: {text:?}"))?;
    let month = digits(&bytes[5..7]).ok_or_else(|| format!("Invalid isoformat string: {text:?}"))?;
    let day = digits(&bytes[8..10]).ok_or_else(|| format!("Invalid isoformat string: {text:?}"))?;
    if year < 1 {
        return Err("year 0 is out of range".to_string());
    }
    if !(1..=12).contains(&month) {
        return Err("month must be in 1..12".to_string());
    }
    if day < 1 || day > days_in_month(year, month) {
        return Err("day is out of range for month".to_string());
    }
    Ok(days_from_civil(year, month, day))
}

/// An ISO 8601 date-time: `YYYY-MM-DD`, optionally a separator, `HH[:MM[:SS[.fff[fff]]]]`
/// and an offset `±HH:MM[:SS[.ffffff]]` or `Z`.
pub(crate) fn parse_datetime(text: &str) -> Result<DateTime, String> {
    let invalid = || format!("Invalid isoformat string: {text:?}");
    let text = text.strip_suffix('Z').map_or_else(|| text.to_string(), |t| format!("{t}+00:00"));
    if !text.is_char_boundary(10.min(text.len())) {
        return Err(invalid());
    }
    let (date, rest) = text.split_at(10.min(text.len()));
    let days = parse_date(date).map_err(|_| invalid())?;
    if rest.is_empty() {
        return Ok(DateTime { local_micros: i128::from(days) * DAY_MICROS, offset_micros: None });
    }
    let mut chars = rest.chars();
    chars.next();
    let time = chars.as_str();
    let (clock, offset) = match time.find(['+', '-']) {
        Some(at) => (&time[..at], Some(&time[at..])),
        None => (time, None),
    };
    let local = parse_clock(clock, false).ok_or_else(invalid)?;
    let offset_micros = match offset {
        None => None,
        Some(offset) => {
            let sign = if offset.starts_with('-') { -1 } else { 1 };
            let micros = parse_clock(&offset[1..], true).ok_or_else(invalid)?;
            if micros >= DAY_MICROS {
                return Err(invalid());
            }
            Some(sign * micros)
        }
    };
    Ok(DateTime { local_micros: i128::from(days) * DAY_MICROS + local, offset_micros })
}

const DAY_MICROS: i128 = 86_400_000_000;

/// Microseconds into the day of `HH[:MM[:SS[.fff[fff]]]]`; an offset needs at least `HH:MM`.
fn parse_clock(text: &str, offset: bool) -> Option<i128> {
    let (clock, fraction) = match text.split_once('.') {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (text, None),
    };
    let parts: Vec<&str> = clock.split(':').collect();
    if parts.len() > 3 || (offset && parts.len() < 2) || parts.iter().any(|p| p.len() != 2) {
        return None;
    }
    if fraction.is_some() && parts.len() != 3 {
        return None;
    }
    let fields: Vec<u32> = parts.iter().map(|p| digits(p.as_bytes())).collect::<Option<_>>()?;
    let (hour, minute, second) = (fields[0], *fields.get(1).unwrap_or(&0), *fields.get(2).unwrap_or(&0));
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let micros = match fraction {
        None => 0,
        Some(f) if f.len() == 3 => digits(f.as_bytes())? * 1000,
        Some(f) if f.len() == 6 => digits(f.as_bytes())?,
        Some(_) => return None,
    };
    Some((i128::from(hour) * 3600 + i128::from(minute) * 60 + i128::from(second)) * 1_000_000 + i128::from(micros))
}

fn digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    bytes.iter().try_fold(0u32, |n, b| n.checked_mul(10)?.checked_add(u32::from(b - b'0')))
}

fn is_leap(year: u32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 if is_leap(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days from 0001-01-01 to the date: Howard Hinnant's `days_from_civil`, shifted.
fn days_from_civil(year: u32, month: u32, day: u32) -> i64 {
    let y = i64::from(year) - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_parse_only_in_the_strict_form() {
        assert!(parse_date("2020-06-30").is_ok());
        assert!(parse_date("2020-02-29").is_ok());
        assert!(parse_date("2019-02-29").is_err());
        assert!(parse_date("30/06/2020").is_err());
        assert!(parse_date("20200630").is_err());
        assert!(parse_date("2020-6-30").is_err());
        assert!(parse_date("2020-06-30") < parse_date("2020-07-01"));
    }

    #[test]
    fn zoned_times_compare_by_instant_and_naive_with_zoned_not_at_all() {
        let utc = parse_datetime("2100-01-01T00:00:00Z").unwrap();
        let ahead = parse_datetime("2100-01-01T01:00:00+01:00").unwrap();
        let naive = parse_datetime("2100-01-01T00:00:00").unwrap();
        assert_eq!(utc.cmp(ahead), Some(Ordering::Equal));
        assert_eq!(utc.cmp(naive), None);
        assert!(parse_datetime("2100-01-01").is_ok());
        assert!(parse_datetime("2100-01-01T10:30:00.123").is_ok());
        assert!(parse_datetime("2100-01-01T10:30:00.12").is_err());
        assert!(parse_datetime("2100-01-01T25:00").is_err());
    }
}
