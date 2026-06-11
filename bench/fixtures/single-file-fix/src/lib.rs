/// Return the sum of elements in `slice` up to (but not including) `limit`.
/// If `limit` is greater than the slice length, sum the entire slice.
pub fn partial_sum(slice: &[i32], limit: usize) -> i32 {
    let end = limit.min(slice.len());
    slice[0..=end].iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_partial_sum_full() {
        assert_eq!(partial_sum(&[1, 2, 3, 4, 5], 5), 15);
    }

    #[test]
    fn test_partial_sum_partial() {
        assert_eq!(partial_sum(&[1, 2, 3, 4, 5], 3), 6);
    }

    #[test]
    fn test_partial_sum_over_limit() {
        assert_eq!(partial_sum(&[1, 2, 3], 10), 6);
    }
}
