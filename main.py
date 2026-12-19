"""Entrypoint chat tương tác cho SiroTech Helpdesk Agent (hỗ trợ lưu, switch & xóa phiên).

Chạy:
  .venv\\Scripts\\python main.py
  .venv\\Scripts\\python main.py --session chat-01
  .venv\\Scripts\\python main.py --customer KH-001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.agent import SYSTEM_PROMPT, HelpdeskSession, get_llm_client
from src.cache_manager import FAQResponseCache
from src.config import SESSIONS_DB_FILE, WELCOME_GREETING, get_settings
from src.memory import CustomerMemoryStore
from src.session_store import SessionStore, StoredSession
from src.workflows import get_pending_refund_approval


def _print_help() -> None:
    print(
        "\nLệnh hỗ trợ:\n"
        "  /new [tên_phiên]         Tạo phiên chat mới (tùy chọn đặt tên dễ nhớ)\n"
        "  /sessions                Liệt kê các phiên đã lưu\n"
        "  /switch <tên_hoặc_mã>    Chuyển sang phiên cũ để tiếp tục chat\n"
        "  /delete <tên_hoặc_mã>    Xóa 1 phiên cũ theo tên phiên hoặc mã phiên\n"
        "  /memory                  Xem các fact đã ghi nhớ của khách hàng hiện tại\n"
        "  /pending                 Xem yêu cầu hoàn tiền đang chờ duyệt (interrupt)\n"
        "  /approve [ghi_chú]       Phê duyệt yêu cầu hoàn tiền đang chờ của phiên\n"
        "  /reject [lý_do]          Từ chối yêu cầu hoàn tiền đang chờ của phiên\n"
        "  /stats                   Xem thống kê phiên, token và Prompt Cache\n"
        "  /help                    Xem danh sách lệnh\n"
        "  /exit                    Thoát chương trình\n"
    )


def _restore_helpdesk_session(
    stored: StoredSession,
    *,
    memory_store: CustomerMemoryStore,
    client,
    model: str,
    fast_model: str,
    audit_file: Path,
    response_cache: FAQResponseCache | None = None,
    use_mcp: bool = False,
) -> HelpdeskSession:
    session = HelpdeskSession(
        session_id=stored.session_id,
        customer_id=stored.customer_id,
        memory_store=memory_store,
        client=client,
        model=model,
        fast_model=fast_model,
        trace_file=audit_file,
        response_cache=response_cache,
        use_mcp=use_mcp,
    )
    if stored.history:
        session.history = list(stored.history)
        if session.history[0].get("role") != "system":
            session.history.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    session._last_injected_memory_sig = stored.last_injected_memory_sig
    if stored.stats:
        t = session.cache_telemetry
        t.turns = int(stored.stats.get("turns", 0))
        t.total_prompt_tokens = int(stored.stats.get("total_prompt_tokens", 0))
        t.total_cached_tokens = int(stored.stats.get("total_cached_tokens", 0))
        t.prefix_invalidations = int(stored.stats.get("prefix_invalidations", 0))
        t.keep_warm_pings_sent = int(stored.stats.get("keep_warm_pings_sent", 0))
        saved_pending = stored.stats.get("pending_approval")
        if isinstance(saved_pending, dict) and saved_pending.get("thread_id"):
            cp_db = Path(saved_pending.get("checkpoint_db") or session.checkpoint_db)
            if get_pending_refund_approval(saved_pending["thread_id"], checkpoint_db=cp_db) is not None:
                session.pending_approval = saved_pending
    return session


def main() -> int:
    parser = argparse.ArgumentParser(description="SiroTech Helpdesk Agent — Interactive CLI")
    parser.add_argument("--session", default=None, help="Mã hoặc tên phiên muốn mở/tạo mới")
    parser.add_argument("--customer", default=None, help="Gắn sẵn customer_id (vd: KH-001)")
    parser.add_argument(
        "--audit-file",
        default=None,
        help="Đường dẫn file audit log JSONL (mặc định đọc AUDIT_LOG_FILE trong .env hoặc runs/audit.jsonl)",
    )
    parser.add_argument(
        "--sessions-db",
        default=str(SESSIONS_DB_FILE),
        help=f"Đường dẫn SQLite lưu phiên (mặc định: {SESSIONS_DB_FILE})",
    )
    parser.add_argument(
        "--mcp",
        "--use-mcp",
        dest="mcp",
        action="store_true",
        help="Gọi API đơn hàng/tồn kho/ticket qua MCP Server (#9) thay cho import trực tiếp",
    )
    args = parser.parse_args()

    try:
        client, model = get_llm_client()
    except ValueError as err:
        print(f"[Lỗi cấu hình] {err}", file=sys.stderr)
        print("Hãy mở file .env và điền FITAI_API_KEY trước khi chạy.", file=sys.stderr)
        return 1

    settings = get_settings(load_env_file=False)
    use_mcp = args.mcp or settings.use_mcp
    fast_model = settings.fast_model
    memory_store = CustomerMemoryStore()
    session_store = SessionStore(args.sessions_db)
    faq_cache = FAQResponseCache()
    audit_file = Path(args.audit_file) if args.audit_file else settings.default_audit_log_file

    stored: StoredSession | None = session_store.get_session(args.session) if args.session else None
    if stored is None:
        stored = session_store.create_session(
            session_id=args.session,
            customer_id=args.customer,
            history=[{"role": "system", "content": SYSTEM_PROMPT}],
        )
    active_name = stored.name
    session = _restore_helpdesk_session(
        stored,
        memory_store=memory_store,
        client=client,
        model=model,
        fast_model=fast_model,
        audit_file=audit_file,
        response_cache=faq_cache,
        use_mcp=use_mcp,
    )

    label = f"{session.session_id}" + (f" ({active_name})" if active_name else "")
    print(f"=== SiroTech Helpdesk Agent (model={model} | session={label}) ===")
    print(f"Audit log: {audit_file} | Sessions DB: {args.sessions_db}")
    print("Gõ /help để xem lệnh, hoặc /exit để thoát.")
    if sum(1 for m in session.history if m.get("role") == "user") == 0:
        print(f"\nAgent: {WELCOME_GREETING}")

    while True:
        try:
            user_input = input("\nBạn: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nTạm biệt!")
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/exit", "exit", "quit", "/quit"}:
            print("Tạm biệt!")
            break

        if cmd == "/help":
            _print_help()
            continue

        if cmd == "/sessions":
            items = session_store.list_sessions()
            if not items:
                print("[Sessions] Chưa có phiên nào được lưu.")
            else:
                print(f"[Sessions] ({len(items)} phiên):")
                for it in items:
                    mark = "*" if it["session_id"] == session.session_id else " "
                    name_str = it["name"] or "-"
                    cid_str = it["customer_id"] or "N/A"
                    print(
                        f" {mark} id={it['session_id']} | name={name_str} | "
                        f"customer={cid_str} | turns={it['turns']} | updated={it['updated_at']}"
                    )
            continue

        if cmd == "/new":
            memory_store = CustomerMemoryStore()
            try:
                new_stored = session_store.create_session(
                    name=arg or None,
                    history=[{"role": "system", "content": SYSTEM_PROMPT}],
                )
            except ValueError as err:
                print(f"[Lỗi] {err}")
                continue
            active_name = new_stored.name
            session = _restore_helpdesk_session(
                new_stored,
                memory_store=memory_store,
                client=client,
                model=model,
                fast_model=fast_model,
                audit_file=audit_file,
                response_cache=faq_cache,
                use_mcp=use_mcp,
            )
            name_info = f" | name={active_name}" if active_name else ""
            print(f"[Phiên mới] id={session.session_id}{name_info} (đã nạp lại Memory từ đĩa)")
            print(f"\nAgent: {WELCOME_GREETING}")
            continue

        if cmd == "/switch":
            if not arg:
                print("Cú pháp: /switch <tên_phiên_hoặc_mã_phiên>")
                continue
            target = session_store.get_session(arg)
            if target is None:
                print(f"[Lỗi] Không tìm thấy phiên '{arg}'. Dùng /sessions để xem danh sách.")
                continue
            memory_store = CustomerMemoryStore()
            active_name = target.name
            session = _restore_helpdesk_session(
                target,
                memory_store=memory_store,
                client=client,
                model=model,
                fast_model=fast_model,
                audit_file=audit_file,
                response_cache=faq_cache,
                use_mcp=use_mcp,
            )
            turns = sum(1 for m in session.history if m.get("role") == "user")
            name_info = f" ({active_name})" if active_name else ""
            print(
                f"[Đã chuyển phiên] id={session.session_id}{name_info} | "
                f"customer={session.customer_id or 'N/A'} | turns={turns}"
            )
            continue

        if cmd == "/delete":
            if not arg:
                print("Cú pháp: /delete <tên_phiên_hoặc_mã_phiên>")
                continue
            deleted = session_store.delete_session(arg)
            if deleted is None:
                print(f"[Lỗi] Không tìm thấy phiên '{arg}' để xóa.")
                continue
            del_label = f"{deleted.session_id}" + (f" ({deleted.name})" if deleted.name else "")
            print(f"[Đã xóa phiên] {del_label}")
            if deleted.session_id == session.session_id:
                memory_store = CustomerMemoryStore()
                fresh = session_store.create_session(history=[{"role": "system", "content": SYSTEM_PROMPT}])
                active_name = fresh.name
                session = _restore_helpdesk_session(
                    fresh,
                    memory_store=memory_store,
                    client=client,
                    model=model,
                    fast_model=fast_model,
                    audit_file=audit_file,
                    response_cache=faq_cache,
                    use_mcp=use_mcp,
                )
                print(f"[Phiên mới tự động] id={session.session_id}")
            continue

        if cmd == "/memory":
            if not session.customer_id:
                print("[Memory] Chưa xác định được customer_id trong phiên này.")
                continue
            facts = session.memory_store.recall(session.customer_id)
            if not facts:
                print(f"[Memory - {session.customer_id}] Chưa có fact nào được lưu.")
            else:
                print(f"[Memory - {session.customer_id}] ({len(facts)} fact active):")
                for f in facts:
                    print(f"  - {f['key']}: {f['value']} (source={f['source']}, date={f['date']})")
            continue

        if cmd == "/pending":
            if not session.pending_approval:
                print("[Pending] Phiên này hiện không có yêu cầu hoàn tiền nào đang chờ duyệt.")
            else:
                print("[Pending — LangGraph interrupt()]")
                print(json.dumps(session.pending_approval.get("approval_request") or session.pending_approval, ensure_ascii=False, indent=2))
                print("Dùng `/approve [ghi_chú]` để duyệt hoặc `/reject [lý_do]` để từ chối.")
            continue

        if cmd in {"/approve", "/reject"}:
            if not session.pending_approval:
                print("[Lỗi] Không có yêu cầu hoàn tiền nào đang chờ duyệt trong phiên này.")
                continue
            approved = cmd == "/approve"
            outcome = session.resolve_refund_approval(approved=approved, approver="manager-cli", note=arg)
            label = "KẾT QUẢ DUYỆT" if approved else "KẾT QUẢ TỪ CHỐI"
            print(f"[{label}] {outcome.get('message') or outcome}")
            t = session.cache_telemetry
            session_store.save_session(
                session_id=session.session_id,
                customer_id=session.customer_id,
                history=session.history,
                last_injected_memory_sig=session._last_injected_memory_sig,
                name=active_name,
                stats={
                    "turns": t.turns,
                    "total_prompt_tokens": t.total_prompt_tokens,
                    "total_cached_tokens": t.total_cached_tokens,
                    "prefix_invalidations": t.prefix_invalidations,
                    "keep_warm_pings_sent": t.keep_warm_pings_sent,
                    "pending_approval": session.pending_approval,
                },
            )
            continue

        if cmd == "/stats":
            t = session.cache_telemetry
            print(
                f"[Stats] session={session.session_id} | name={active_name or '-'} | "
                f"customer={session.customer_id or 'N/A'} | turns={t.turns} | "
                f"prompt_tokens={t.total_prompt_tokens} | cached_tokens={t.total_cached_tokens} "
                f"({t.cache_hit_rate:.1%}) | prefix_invalidations={t.prefix_invalidations}"
            )
            continue

        try:
            res = session.send(user_input)
        except Exception as err:
            print(f"\n[Lỗi gọi LLM] {err}")
            continue

        t = session.cache_telemetry
        session_store.save_session(
            session_id=session.session_id,
            customer_id=session.customer_id,
            history=session.history,
            last_injected_memory_sig=session._last_injected_memory_sig,
            name=active_name,
            stats={
                "turns": t.turns,
                "total_prompt_tokens": t.total_prompt_tokens,
                "total_cached_tokens": t.total_cached_tokens,
                "prefix_invalidations": t.prefix_invalidations,
                "keep_warm_pings_sent": t.keep_warm_pings_sent,
                "pending_approval": session.pending_approval,
            },
        )

        cid_label = res.customer_id or "chưa định danh"
        cite_tag = ""
        if res.citation_check is not None:
            cite_status = "PASS" if res.citation_check.get("passed") else "WARN"
            cite_tag = f" | citations={cite_status}"
        print(
            f"\nAgent [{res.stop_reason} | steps={res.steps_used} | tools={res.tool_calls_used} | "
            f"tokens={res.total_tokens} | customer={cid_label}{cite_tag}]:\n{res.answer}"
        )

        if res.stop_reason == "awaiting_approval" and res.pending_approval:
            req = res.pending_approval.get("approval_request") or {}
            print("\n" + "=" * 64)
            print("[CỔNG PHÊ DUYỆT QUẢN LÝ — LangGraph interrupt()]")
            print("Tham số thực tế sẽ được thực thi nếu duyệt:")
            print(json.dumps(req, ensure_ascii=False, indent=2))
            print("=" * 64)
            try:
                choice = input("Quản lý chọn [D] Duyệt / [T] Từ chối / [B] Để sau: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "b"

            if choice in {"d", "duyet", "duyệt", "y", "yes", "approve"}:
                note = input("Ghi chú quản lý (Enter để bỏ qua): ").strip()
                outcome = session.resolve_refund_approval(approved=True, approver="manager-cli", note=note)
                print(f"\n[KẾT QUẢ DUYỆT] {outcome.get('message')}")
            elif choice in {"t", "tu choi", "từ chối", "n", "no", "reject"}:
                note = input("Lý do từ chối (Enter để bỏ qua): ").strip()
                outcome = session.resolve_refund_approval(approved=False, approver="manager-cli", note=note)
                print(f"\n[KẾT QUẢ TỪ CHỐI] {outcome.get('message')}")
            else:
                print(f"\n[ĐÃ GIỮ TRẠNG THÁI CHỜ DUYỆT] thread_id={res.pending_approval.get('thread_id')}")

            session_store.save_session(
                session_id=session.session_id,
                customer_id=session.customer_id,
                history=session.history,
                last_injected_memory_sig=session._last_injected_memory_sig,
                name=active_name,
                stats={
                    "turns": t.turns,
                    "total_prompt_tokens": t.total_prompt_tokens,
                    "total_cached_tokens": t.total_cached_tokens,
                    "prefix_invalidations": t.prefix_invalidations,
                    "keep_warm_pings_sent": t.keep_warm_pings_sent,
                    "pending_approval": session.pending_approval,
                },
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
