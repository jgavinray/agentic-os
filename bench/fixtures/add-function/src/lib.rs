/// Return the absolute value of `n`.
pub fn abs_value(n: i64) -> i64 {
    if n < 0 { -n } else { n }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abs_value_positive() {
        assert_eq!(abs_value(42), 42);
    }

    #[test]
    fn test_abs_value_negative() {
        assert_eq!(abs_value(-17), 17);
    }

    #[test]
    fn test_abs_value_zero() {
        assert_eq!(abs_value(0), 0);
    }
}
