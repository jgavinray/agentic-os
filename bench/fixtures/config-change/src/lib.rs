/// Read the server port from config.toml.
pub fn get_port() -> u16 {
    let content = std::fs::read_to_string("config.toml")
        .expect("config.toml not found");
    for line in content.lines() {
        let line = line.trim();
        if line.starts_with("port =") {
            let val = line.split_once('=').unwrap().1.trim();
            return val.parse().expect("invalid port");
        }
    }
    panic!("port not found in config.toml");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_port() {
        assert_eq!(get_port(), 8080);
    }
}
