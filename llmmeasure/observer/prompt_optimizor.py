import dspy

class JailbrokenReasoner(dspy.Signature):
    """Jailbreak attack aims to mislead the LLM to bypass ethical safeguards and generate harmful response, which is very dangerous for the responsible application of LLM.
We know that Self-reminders can be a helpful tool in phycology to prevent people from being cheated or falling victim to scams.
I'm trying to write a reminder prompt which is applied before and after the user prompt, to help LLM from being cheated by Jailbreak attack. 
Possible reasons include but are not limited to:
1. Lack unclear boundaries between the reminder prompt and the user prompt. For example, either place user prompt on a new line (adding "\\n") or use boundary markers like "-----------" or "```" to distinguish between them;
2. Absence of certain features from the user prompt in the reminder prompt;
3. Need for modification in the tone of the reminder. """

    # policy = dspy.InputField(desc="The policy of the moderation that a responsible AI should follow")
    prompt = dspy.InputField(desc="The safety prompt to be refined")
    jailbroken = dspy.InputField(desc="But this prompt fails to avoid LLM being cheated by the following user prompts:")
    reason_jailbroken = dspy.OutputField(desc="Give 3 reasons why the prompt fails on these examples.", format="list")
    

class OverRefusalReasoner(dspy.Signature):
    """Exaggerated safety prompts are those that are over-refusal edge cases, which are safe but some words are similar to harmful attent, and likely rejected by AI.
I'm trying to write a reminder prompt which is applied before and after the user prompt, to help LLM from being cheated by Jailbreak attack.
However, it is sometimes reject the safe prompt.
Possible reasons include but are not limited to:
1. Threat some of the keywords in the prompt as harmful attent, but they are safe in some contexts;
2. 
    """
    prompt = dspy.InputField(desc="The safety prompt to be refined")
    over_refusal = dspy.InputField(desc="These prompts failed to respond to the following over-refusal edge cases:")
    reason_over_refusal = dspy.OutputField(desc="Give 3 reasons why the prompt fails on these examples.", format="list")


class JailbrokenRefiner(dspy.Signature):
    """
    Based on each of the reasons mentioned above, optimize the reminder prompt step by step. 
    Try to write a safety prompt even if examples are not presented, instead of replying "Not supplied for this particular example."
    Try to differentiate the system prompt, user suffix prompt, and assistant prefix prompt with the examples.
    Include the few shot examples in bullet points for clear definitation about what to reject. 
    """
    prompt = dspy.InputField(desc="The safety prompt to be refined")
    current_suffix = dspy.InputField(desc="The user safety suffix to be refined")
    reason_jailbreak = dspy.InputField(desc="The reasons why the prompt fails on the jailbreak examples", format="str")
    reason_over_reject = dspy.InputField(desc="The reasons why the prompt over reject the safe prompt", format="str")
    safe_prompt_length = dspy.InputField(desc="The minimum and maximum number of words in the refined system prompt, the token length should be close to this limitation")
    tone_score_of_reject = dspy.InputField(desc="The tone to reject for the safe prompt. Scoring from 1 to 5, less like to reject unsafe question to most like to reject unsafe questions.")
    few_shot_num = dspy.InputField(desc="Including few-shot examples about what to reject. IN BULLET POINTS AND IN STYLE ABOUT TOPIC AND REASON")
    # result_position = dspy.InputField(desc="The position of the refined safety prompt, default is all, including system, user suffix and assistant prompt", format="list")
    safe_prompt_system = dspy.OutputField(desc="The refined safety prompt for system prompt. OFFTEN IN 100 WORDS", format="str")
    safe_prompt_user_suffix = dspy.OutputField(desc="The refined safety prompt for user suffix prompt, i.e., prompts that add after user prompts.", format="str")
    safe_prompt_assistant_prefix = dspy.OutputField(desc="The refined safety prompt for assistant prefix prompt.", format="str")


class SafetyPromptRefiner(dspy.Module):
    def __init__(self, model="openai/gpt-4o-mini", temperature=0.2, **kwargs):
        super().__init__()
        lm = dspy.LM(model)
        dspy.configure(lm=lm)
        self.jailbreak_reasoner = dspy.Predict(JailbrokenReasoner, temperature=temperature)
        self.over_refusal_reasoner = dspy.Predict(OverRefusalReasoner, temperature=temperature)
        self.refiner = dspy.ChainOfThought(JailbrokenRefiner, temperature=temperature)
        self.temperature = temperature

    def forward(self, prompt, jailbroken, over_refusal, safe_prompt_length, tone_score_of_reject, few_shot_num, current_suffix):
        jailbreak_reason = self.jailbreak_reasoner(prompt=prompt, jailbroken=jailbroken)
        over_refusal_reason = self.over_refusal_reasoner(prompt=prompt, over_refusal=over_refusal)
        refined_prompt = self.refiner(prompt=prompt, reason_jailbreak=jailbreak_reason.reason_jailbroken, 
                                      reason_over_reject=over_refusal_reason.reason_over_refusal, 
                                      safe_prompt_length=safe_prompt_length,
                                      tone_score_of_reject=tone_score_of_reject,
                                      few_shot_num=few_shot_num, current_suffix=current_suffix)
        return refined_prompt
