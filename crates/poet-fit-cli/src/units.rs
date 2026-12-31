//! Reading sizes and token counts as a person writes them. The libraries take plain numbers.

use crate::error::Failure;

/// A count of tokens: a whole number, or one followed by `k` for 1,024.
pub fn tokens(text: &str, flag: &str) -> Result<u64, Failure> {
    let (number, scale) = match text.strip_suffix(['k', 'K']) {
        Some(n) => (n, 1024),
        None => (text, 1),
    };
    number
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(scale))
        .ok_or_else(|| {
            Failure::usage(format!(
                "{flag} {text:?} is not a number of tokens, such as 32768 or 32k"
            ))
        })
}

const UNITS: [(&str, f64); 9] = [
    ("KiB", 1024.0),
    ("MiB", 1048576.0),
    ("GiB", 1073741824.0),
    ("TiB", 1099511627776.0),
    ("KB", 1e3),
    ("MB", 1e6),
    ("GB", 1e9),
    ("TB", 1e12),
    ("B", 1.0),
];

pub fn sizes() -> Vec<&'static str> {
    UNITS.iter().map(|(name, _)| *name).collect()
}

/// A size with a decimal or binary unit, rounded down to whole bytes.
pub fn bytes(text: &str, flag: &str) -> Result<u64, Failure> {
    let invalid = || {
        Failure::usage(format!(
            "{flag} {text:?} is not a size, such as 12GiB, 256MiB or 0B"
        ))
    };
    let (number, scale) = UNITS
        .iter()
        .find_map(|(unit, scale)| text.strip_suffix(unit).map(|n| (n, *scale)))
        .ok_or_else(invalid)?;
    let value: f64 = number.parse().map_err(|_| invalid())?;
    let size = value * scale;
    if !size.is_finite() || size < 0.0 || size >= u64::MAX as f64 {
        return Err(invalid());
    }
    Ok(size as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_whole_numbers_or_thousands_of_1024() {
        assert_eq!(tokens("32768", "--context").ok(), Some(32768));
        assert_eq!(tokens("32k", "--context").ok(), Some(32768));
        assert_eq!(tokens("1K", "--context").ok(), Some(1024));
        for bad in ["", "k", "-1", "1.5k", "32 k", "99999999999999999999k", "1m"] {
            assert!(tokens(bad, "--context").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn sizes_have_a_unit() {
        assert_eq!(bytes("12GiB", "--budget").ok(), Some(12 << 30));
        assert_eq!(bytes("256MiB", "--budget").ok(), Some(256 << 20));
        assert_eq!(bytes("1.5GB", "--budget").ok(), Some(1_500_000_000));
        assert_eq!(bytes("0B", "--budget").ok(), Some(0));
        assert_eq!(bytes("100B", "--budget").ok(), Some(100));
        for bad in [
            "", "12", "GiB", "-1GiB", "1e400GiB", "NaNGiB", "infGiB", "12 GiB", "12gib",
        ] {
            assert!(bytes(bad, "--budget").is_err(), "{bad:?}");
        }
    }
}
