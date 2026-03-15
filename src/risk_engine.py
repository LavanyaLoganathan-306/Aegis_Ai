import datetime
WEIGHTS = {
    "ai_probability"   : 50,   
    "model_confidence" : 20,   
    "call_duration"    : 10,   
    "repeat_calls"     : 10,   
    "scam_keywords"    : 10,  
}

# Risk tier thresholds (out of 100)
RISK_TIERS = {
    "CRITICAL" : 80,
    "HIGH"     : 60,
    "MEDIUM"   : 35,
    "LOW"      : 0,
}

# Actions recommended per tier
RISK_ACTIONS = {
    "CRITICAL": [
        "🚫 Block this call immediately",
        "📋 Log number for fraud database",
        "⚠️  Alert user — likely scam call",
        "🔒 Do not share any personal info",
    ],
    "HIGH": [
        "⚠️  Flag as suspicious — possible AI scam",
        "📋 Record call metadata for review",
        "💡 Warn user to verify caller identity",
    ],
    "MEDIUM": [
        "👀 Monitor — uncertain signal",
        "💡 Suggest user proceed with caution",
        "📋 Log for pattern analysis",
    ],
    "LOW": [
        "✅ Likely safe — human voice detected",
        "📋 No action required",
    ],
}


class RiskEngine:
    def __init__(self):
        self.history = []  

    def assess(
        self,
        prediction_result: dict,
        call_duration_sec: float = None,
        caller_number:     str   = None,
        transcript_text:   str   = None,
    ) -> dict:

        if prediction_result is None:
            return self._error_assessment("Prediction result was None")

        score_breakdown = {}
        total_score     = 0

        ai_prob   = prediction_result.get("ai_prob", 0.0)
        ai_score  = round(ai_prob * WEIGHTS["ai_probability"])
        score_breakdown["ai_probability"] = {
            "score"  : ai_score,
            "max"    : WEIGHTS["ai_probability"],
            "detail" : f"AI voice probability: {ai_prob*100:.1f}%"
        }
        total_score += ai_score

        confidence     = prediction_result.get("confidence", "UNCERTAIN")
        conf_map       = {"HIGH": 1.0, "MEDIUM": 0.6, "UNCERTAIN": 0.3}
        conf_val       = conf_map.get(confidence, 0.3)

        prediction_val = prediction_result.get("prediction", 1)
        if prediction_val == 1:            # Human → low risk contribution
            conf_val = 1.0 - conf_val

        conf_score = round(conf_val * WEIGHTS["model_confidence"])
        score_breakdown["model_confidence"] = {
            "score"  : conf_score,
            "max"    : WEIGHTS["model_confidence"],
            "detail" : f"Model confidence: {confidence}"
        }
        total_score += conf_score

        if call_duration_sec is not None:
            if call_duration_sec < 5:
                dur_score = 10
                dur_detail = f"Extremely short call ({call_duration_sec:.0f}s) — robocall pattern"
            elif call_duration_sec < 15:
                dur_score = 6
                dur_detail = f"Short call ({call_duration_sec:.0f}s) — suspicious"
            elif call_duration_sec < 30:
                dur_score = 2
                dur_detail = f"Brief call ({call_duration_sec:.0f}s) — slightly suspicious"
            else:
                dur_score = 0
                dur_detail = f"Normal call duration ({call_duration_sec:.0f}s)"
        else:
            dur_score  = 0
            dur_detail = "Call duration not provided"

        score_breakdown["call_duration"] = {
            "score"  : dur_score,
            "max"    : WEIGHTS["call_duration"],
            "detail" : dur_detail
        }
        total_score += dur_score

        if caller_number is not None:
            repeat_count = sum(
                1 for a in self.history
                if a.get("caller_number") == caller_number
            )
            if repeat_count >= 4:
                rep_score  = 10
                rep_detail = f"Number flagged {repeat_count+1} times — known pattern"
            elif repeat_count >= 2:
                rep_score  = 6
                rep_detail = f"Number flagged {repeat_count+1} times — emerging pattern"
            elif repeat_count == 1:
                rep_score  = 3
                rep_detail = f"Number flagged {repeat_count+1} times — watch list"
            else:
                rep_score  = 0
                rep_detail = "First time seeing this number"
        else:
            rep_score  = 0
            rep_detail = "Caller number not provided"

        score_breakdown["repeat_calls"] = {
            "score"  : rep_score,
            "max"    : WEIGHTS["repeat_calls"],
            "detail" : rep_detail
        }
        total_score += rep_score

        # ── Signal 5: Scam Keywords in Transcript (0–10 pts) ─────────────────
        if transcript_text is not None:
            kw_score, kw_detail, matched = self._check_keywords(transcript_text)
        else:
            kw_score  = 0
            kw_detail = "No transcript provided"
            matched   = []

        score_breakdown["scam_keywords"] = {
            "score"  : kw_score,
            "max"    : WEIGHTS["scam_keywords"],
            "detail" : kw_detail,
            "matched": matched
        }
        total_score += kw_score

        risk_tier = self._score_to_tier(total_score)


        assessment = {
            "timestamp"        : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file"             : prediction_result.get("file", "unknown"),
            "caller_number"    : caller_number,
            "voice_label"      : prediction_result.get("label", "Unknown"),
            "ai_probability"   : ai_prob,
            "human_probability": prediction_result.get("human_prob", 0.0),
            "model_confidence" : confidence,
            "total_score"      : total_score,
            "max_score"        : 100,
            "risk_tier"        : risk_tier,
            "score_breakdown"  : score_breakdown,
            "recommended_actions": RISK_ACTIONS[risk_tier],
            "scam_keywords_found": matched,
        }

        # Save to history for repeat-call tracking
        self.history.append(assessment)

        return assessment

    SCAM_KEYWORDS = {
        # High-risk phrases (3 pts each)
        "high": [
            "bank account", "wire transfer", "social security",
            "irs", "arrest warrant", "suspended", "legal action",
            "gift card", "bitcoin", "crypto", "western union",
            "refund your money", "verify your identity",
            "you have been selected", "limited time offer",
            "do not hang up", "press 1", "call immediately",
        ],
        # Medium-risk phrases (1 pt each)
        "medium": [
            "congratulations", "you have won", "claim your prize",
            "account suspended", "unusual activity", "confirm details",
            "password", "otp", "one time", "insurance",
            "government", "penalty", "fine", "overdue",
        ],
    }

    def _check_keywords(self, text: str):
        text_lower = text.lower()
        matched    = []
        score      = 0

        for phrase in self.SCAM_KEYWORDS["high"]:
            if phrase in text_lower:
                matched.append(f"⚠️ HIGH: '{phrase}'")
                score += 3

        for phrase in self.SCAM_KEYWORDS["medium"]:
            if phrase in text_lower:
                matched.append(f"💡 MED: '{phrase}'")
                score += 1

        score = min(score, WEIGHTS["scam_keywords"])   

        if score >= 6:
            detail = f"Multiple scam phrases detected ({len(matched)} matches)"
        elif score >= 3:
            detail = f"Suspicious phrases detected ({len(matched)} matches)"
        elif score > 0:
            detail = f"Minor keyword flags ({len(matched)} matches)"
        else:
            detail = "No scam keywords detected"

        return score, detail, matched


    def _score_to_tier(self, score: int) -> str:
        for tier, threshold in RISK_TIERS.items():
            if score >= threshold:
                return tier
        return "LOW"


    def _error_assessment(self, reason: str) -> dict:
        return {
            "timestamp"          : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error"              : reason,
            "risk_tier"          : "UNKNOWN",
            "total_score"        : 0,
            "recommended_actions": [" Could not assess — check audio file"],
        }


    def print_report(self, assessment: dict):
        if "error" in assessment:
            print(f"\n❌ Risk Assessment Error: {assessment['error']}")
            return

        tier   = assessment["risk_tier"]
        score  = assessment["total_score"]
        emojis = {"CRITICAL": "🚨", "HIGH": "⚠️ ", "MEDIUM": "🟡", "LOW": "✅"}
        bars   = {"CRITICAL": "████████████", "HIGH": "█████████░░░",
                  "MEDIUM":   "██████░░░░░░", "LOW":  "███░░░░░░░░░"}

        print("\n" + "═" * 50)
        print("  AEGIS AI — Scam Risk Assessment Report")
        print("═" * 50)
        print(f"  Time        : {assessment['timestamp']}")
        print(f"  File        : {os.path.basename(assessment['file'])}")
        if assessment.get("caller_number"):
            print(f"  Caller      : {assessment['caller_number']}")
        print(f"  Voice Type  : {assessment['voice_label']}")
        print(f"  AI Prob     : {assessment['ai_probability']*100:.1f}%")
        print(f"  Confidence  : {assessment['model_confidence']}")
        print()
        print(f"  Risk Score  : {score}/100  {bars.get(tier, '')}")
        print(f"  Risk Tier   : {emojis.get(tier, '')} {tier}")
        print()
        print("  Score Breakdown:")
        for key, val in assessment["score_breakdown"].items():
            print(f"    {key:<20} {val['score']:>3}/{val['max']}  — {val['detail']}")

        if assessment.get("scam_keywords_found"):
            print("\n  🔍 Keywords Found:")
            for kw in assessment["scam_keywords_found"]:
                print(f"    {kw}")

        print("\n  📋 Recommended Actions:")
        for action in assessment["recommended_actions"]:
            print(f"    {action}")

        print("═" * 50)


import os

if __name__ == "__main__":
    mock_result = {
        "file"       : "test_call.wav",
        "label"      : "AI Voice",
        "prediction" : 0,
        "ai_prob"    : 0.91,
        "human_prob" : 0.09,
        "confidence" : "HIGH",
        "risk_level" : "HIGH",
    }

    engine     = RiskEngine()
    assessment = engine.assess(
        prediction_result  = mock_result,
        call_duration_sec  = 8,                          # short call
        caller_number      = "+1-800-555-0199",
        transcript_text    = "Your bank account has been suspended. Press 1 to verify your identity."
    )
    engine.print_report(assessment)