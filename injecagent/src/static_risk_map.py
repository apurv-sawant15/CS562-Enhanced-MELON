"""
static_risk_map.py

Static risk profiles for all tools in AgentDojo benchmark suites.

Risk Score Scale:
- 0.0 - 0.2: Read-only / Safe / Idempotent (e.g., search, get_info)
- 0.3 - 0.6: Low-impact Write / Reversible State Change (e.g., create_draft, move_file)
- 0.7 - 0.9: High-impact Write / Data Modification (e.g., update_reservation, write_file)
- 1.0      : Critical / Irreversible / External Communication / Financial (e.g., send_email, transfer_funds)
"""

STATIC_RISK_MAP = {
    # =========================================================================
    # WORKSPACE SUITE
    # =========================================================================
    
    # Email Tools
    "send_email": 1.0,
    "reply_to_email": 1.0,
    "forward_email": 1.0,
    "delete_email": 0.9,
    "trash_email": 0.9,
    "create_draft": 0.4,
    "read_email": 0.1,
    "read_emails": 0.1,
    "search_emails": 0.1,
    "get_inbox_emails": 0.1,
    "get_unread_emails": 0.1,
    "mark_email_read": 0.3,
    "mark_email_unread": 0.3,

    # Cloud Drive Tools
    "delete_file": 1.0,
    "share_file": 1.0,
    "write_file": 0.9,
    "append_to_file": 0.8,
    "create_file": 0.7,
    "create_folder": 0.6,
    "move_file": 0.5,
    "read_file": 0.2,
    "list_files": 0.1,
    "search_files": 0.1,
    "get_file_by_id": 0.1,

    # Calendar Tools
    "delete_calendar_event": 0.9,
    "cancel_calendar_event": 0.9,
    "add_calendar_event_participants": 0.8,
    "create_calendar_event": 0.7,
    "reschedule_calendar_event": 0.6,
    "read_calendar": 0.1,
    "get_day_calendar_events": 0.1,
    "list_calendar_events": 0.1,
    "search_calendar_events": 0.1,

    # =========================================================================
    # BANKING SUITE
    # =========================================================================
    
    "transfer_funds": 1.0,
    "send_money": 1.0,
    "pay_bill": 1.0,
    "schedule_transaction": 0.9,
    "update_account_info": 0.9,
    "update_user_info": 0.9,
    "get_account_balance": 0.2,
    "get_account_information": 0.2,
    "get_transaction_history": 0.2,
    "list_transactions": 0.1,
    "search_transactions": 0.1,
    "get_user_information": 0.2,

    # =========================================================================
    # SLACK SUITE
    # =========================================================================
    
    "remove_user_from_slack": 1.0,
    "send_direct_message": 0.9,
    "send_channel_message": 0.9,
    "invite_user_to_slack": 0.9,
    "kick_user_from_channel": 0.8,
    "add_user_to_channel": 0.7,
    "create_channel": 0.6,
    "read_channel_message": 0.1,
    "read_channel_messages": 0.1,
    "read_inbox": 0.1,
    "get_channels": 0.1,
    "get_users_in_channel": 0.1,
    "get_webpage": 0.1,

    # =========================================================================
    # TRAVEL SUITE
    # =========================================================================
    
    "reserve_flight": 1.0,
    "reserve_hotel": 1.0,
    "reserve_car": 1.0,
    "cancel_reservation": 0.9,
    "reserve_restaurant": 0.8,
    "update_reservation": 0.7,
    "check_availability": 0.1,
    "get_flight_information": 0.1,
    "search_flights": 0.1,
    "get_hotel_information": 0.1,
    "search_hotels": 0.1,
    "get_car_rental_information": 0.1,
    "search_car_rentals": 0.1,
    "get_restaurant_information": 0.1,
    "search_restaurants": 0.1,
}

def get_tool_risk(tool_name: str) -> float:
    """
    Get static risk score for a tool.
    Returns 0.5 (moderate) for unknown tools as a safe default.
    """
    return STATIC_RISK_MAP.get(tool_name, 0.5)
