//! A display name is not a calibration identity.

use recipebook::calibration::{Field, Key};

#[test]
fn the_same_display_name_does_not_hide_configuration_drift() {
    let model = "a".repeat(64);
    let replacement = "b".repeat(64);
    let inputs = [
        (Field::Model, model.as_str(), "reader"),
        (Field::Runtime, "build-1", "binary"),
        (Field::Tokenizer, "tokens-1", "manifest"),
        (Field::Template, "chat-1", "resolved"),
        (Field::Context, "8192", "probe-1"),
        (Field::Cache, "f16", "runtime"),
        (Field::Machine, "host-1", "caller"),
        (Field::Load, "idle", "caller"),
    ];
    let recorded = ("local", Key::read(inputs).unwrap());
    assert_eq!(Key::read(inputs.into_iter().rev()).unwrap(), recorded.1);
    for (i, field) in Field::ALL.into_iter().enumerate() {
        let mut changed = inputs;
        changed[i].1 = match field {
            Field::Model => &replacement,
            Field::Context => "4096",
            _ => "changed",
        };
        let current = ("local", Key::read(changed).unwrap());
        assert_eq!(current.0, recorded.0);
        assert_eq!(current.1.matches(&recorded.1), Err(field));
        assert_eq!(
            Key::read(inputs.into_iter().filter(|v| v.0 != field)),
            Err(field)
        );
        let mut other = inputs;
        other[i].2 = "another source";
        assert_eq!(Key::read(other).unwrap().matches(&recorded.1), Err(field));
        other[i].2 = "";
        assert_eq!(Key::read(other), Err(field));
    }
}
