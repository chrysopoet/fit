//! What a model's chat template says. The template is a program in the Jinja language, and it
//! comes from a download, so it is only searched, never run. The phrases are here and nowhere else:
//! the adapters find the text of a template, and this decides what it says.

/// The longest template that is read, in bytes. A longer one gives no template facts.
pub const MAX_TEMPLATE_BYTES: u64 = 1 << 20;

/// What a chat template says, each a flag that is true when its text says so. A template that
/// says the same in other words is not detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChatFacts {
    /// The template has a switch for the model's thinking mode: it mentions `enable_thinking`.
    pub thinking_switch: bool,
    /// The template handles the tools a request offers: it mentions `tools`.
    pub tool_calling: bool,
    /// The template refuses a prompt whose user and assistant turns do not alternate.
    pub roles_alternate: bool,
    /// The template refuses a system message that is not the first message.
    pub system_first: bool,
}

/// What a template's text says.
pub fn chat_facts(template: &str) -> ChatFacts {
    let lower = template.to_lowercase();
    let refuses = template.contains("raise_exception");
    ChatFacts {
        thinking_switch: template.contains("enable_thinking"),
        tool_calling: template.contains("tools"),
        roles_alternate: refuses && lower.contains("must alternate"),
        system_first: refuses
            && (lower.contains("must be at the beginning")
                || lower.contains("system message can only be the first message")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_for_thinking_and_a_handling_of_tools_are_found_by_their_names() {
        assert!(chat_facts("{%- if enable_thinking is defined %}{%- endif %}").thinking_switch);
        assert!(
            chat_facts("{%- if tools is defined and tools|length > 0 %}{%- endif %}").tool_calling
        );
        assert_eq!(chat_facts("{{ messages }}"), ChatFacts::default());
        assert_eq!(chat_facts(""), ChatFacts::default());
    }

    #[test]
    fn a_refusal_of_turns_that_do_not_alternate_is_found_in_the_words_real_templates_use() {
        // The words of Devstral's template, and of the Hugging Face templates.
        let devstral = "{{- raise_exception('After the optional system message, conversation roles must alternate user and assistant roles except for tool calls and results.') }}";
        let hugging_face = "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}";
        assert!(chat_facts(devstral).roles_alternate);
        assert!(chat_facts(hugging_face).roles_alternate);
        assert!(
            chat_facts("{{ raise_exception('ROLES MUST ALTERNATE') }}").roles_alternate,
            "any letter case"
        );
    }

    #[test]
    fn a_refusal_of_a_system_message_that_is_not_first_is_found_in_the_words_qwen_uses() {
        assert!(
            chat_facts("{{- raise_exception('System message must be at the beginning.') }}")
                .system_first
        );
        assert!(
            !chat_facts("{{- raise_exception('System message cannot contain images.') }}")
                .system_first
        );
    }

    #[test]
    fn only_a_system_message_refusal_marks_the_sarvam_rule() {
        let phrase = "SYSTEM MESSAGE CAN ONLY BE THE FIRST MESSAGE!";
        assert!(chat_facts(&format!("{{{{ raise_exception('{phrase}') }}}}")).system_first);
        assert!(!chat_facts(phrase).system_first);
        let other = "{{ raise_exception('User message can only be the first message!') }}";
        assert!(!chat_facts(other).system_first);
    }

    #[test]
    fn a_phrase_without_a_refusal_says_nothing() {
        // A comment that names the rule, in a template that never enforces it.
        assert!(
            !chat_facts("{# roles must alternate, but this template never says so #}")
                .roles_alternate
        );
        assert!(!chat_facts("{# the system message must be at the beginning #}").system_first);
    }

    #[test]
    fn each_flag_stands_alone() {
        let c = chat_facts("{{ raise_exception('roles must alternate') }} {{ tools }}");
        assert_eq!(
            c,
            ChatFacts {
                thinking_switch: false,
                tool_calling: true,
                roles_alternate: true,
                system_first: false
            }
        );
    }
}
