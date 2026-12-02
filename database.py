import sqlite3

DATABASE = "deus.db"


def get_connection():

    connection = sqlite3.connect(DATABASE)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (conversation_id)
            REFERENCES conversations(id)
        )
    """)

    connection.commit()

    connection.close()


def create_conversation(
    title="New Conversation"
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        "INSERT INTO conversations (title) VALUES (?)",
        (title,)
    )

    conversation_id = cursor.lastrowid

    connection.commit()

    connection.close()

    return conversation_id


def save_message(
    conversation_id,
    role,
    content
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO messages
        (conversation_id, role, content)
        VALUES (?, ?, ?)
    """, (
        conversation_id,
        role,
        content
    ))

    connection.commit()

    connection.close()


def get_conversations():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM conversations
        ORDER BY created_at DESC
    """)

    conversations = cursor.fetchall()

    connection.close()

    return conversations


def get_messages(
    conversation_id
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM messages
        WHERE conversation_id = ?
        ORDER BY created_at ASC
    """, (
        conversation_id,
    ))

    messages = cursor.fetchall()

    connection.close()

    return messages