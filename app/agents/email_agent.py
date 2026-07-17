"""Email Agent — optionally sends applications via SMTP."""

from __future__ import annotations

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from app.config import get_settings


def send_application_email(
    recipient: str,
    subject: str,
    body: str,
    reply_to: str | None = None,
) -> tuple[bool, str]:
    """
    Send application email via SMTP.
    Returns (success, message).
    """
    settings = get_settings()

    if not settings.has_email:
        return (
            False,
            "Email not configured. Set SMTP_USER and SMTP_PASSWORD in .env "
            "(use a Gmail App Password).",
        )

    if not recipient or "@" not in recipient:
        return False, "Invalid recipient email address."

    try:
        msg = MIMEMultipart()
        msg["From"] = settings.smtp_from or settings.smtp_user
        msg["To"] = recipient
        msg["Subject"] = subject or "Job Application"
        if reply_to:
            msg["Reply-To"] = reply_to

        msg.attach(MIMEText(body, "plain", "utf-8"))

        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30) as server:
            server.starttls()
            server.login(settings.smtp_user, settings.smtp_password)
            server.send_message(msg)

        return True, f"Email sent successfully to {recipient}."
    except Exception as exc:
        return False, f"Failed to send email: {exc}"


def build_email_body(
    cover_letter: str,
    candidate_name: str = "",
    tailored_resume: str = "",
    include_resume: bool = True,
) -> str:
    """Compose a plain-text application email body."""
    parts = [cover_letter.strip()]
    if include_resume and tailored_resume.strip():
        parts.append("\n\n--- Resume ---\n")
        parts.append(tailored_resume.strip())
    if candidate_name:
        parts.append(f"\n\n— {candidate_name}")
    return "\n".join(parts)
