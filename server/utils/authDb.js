const fs = require('fs');
const path = require('path');

const DB_PATH = path.join(__dirname, '../models/users.db');
const JSON_BACKUP = path.join(__dirname, '../models/users.json');

let sqliteDb = null;
let useSqlite = false;

try {
    const { DatabaseSync } = require('node:sqlite');
    sqliteDb = new DatabaseSync(DB_PATH);
    useSqlite = true;
    console.log('[Auth DB] Successfully initialized persistent SQLite database at:', DB_PATH);

    // Create table and indices
    sqliteDb.exec(`
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'viewer',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
    `);

    // Migrate existing accounts from users.json on first boot
    if (fs.existsSync(JSON_BACKUP)) {
        try {
            const rawJson = fs.readFileSync(JSON_BACKUP, 'utf8');
            const jsonUsers = JSON.parse(rawJson);
            if (Array.isArray(jsonUsers) && jsonUsers.length > 0) {
                const insertStmt = sqliteDb.prepare(`
                    INSERT OR IGNORE INTO users (id, email, password, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                `);

                let migratedCount = 0;
                for (const u of jsonUsers) {
                    if (u.id && u.email && u.password) {
                        insertStmt.run(
                            String(u.id),
                            String(u.email).toLowerCase(),
                            String(u.password),
                            String(u.role || 'viewer'),
                            String(u.createdAt || new Date().toISOString())
                        );
                        migratedCount++;
                    }
                }
                console.log(`[Auth DB] Verified/Migrated ${migratedCount} accounts from users.json into persistent SQLite.`);
            }
        } catch (migErr) {
            console.warn('[Auth DB] Notice during JSON migration:', migErr.message);
        }
    }
} catch (err) {
    console.warn('[Auth DB] node:sqlite initialization notice:', err.message, '- Using resilient in-memory & file storage fallback.');
    useSqlite = false;
}

// Helper to sync JSON file backup for cross-system durability
function syncJsonBackup(users) {
    try {
        fs.writeFileSync(JSON_BACKUP, JSON.stringify(users, null, 2));
    } catch (e) {
        console.warn('[Auth DB] Backup sync warning:', e.message);
    }
}

const authDb = {
    isUsingSqlite: () => useSqlite,

    getAllUsers: () => {
        if (useSqlite && sqliteDb) {
            try {
                const stmt = sqliteDb.prepare('SELECT id, email, password, role, created_at as createdAt FROM users');
                return stmt.all();
            } catch (err) {
                console.error('[Auth DB] Error fetching all users from SQLite:', err.message);
            }
        }
        // Fallback
        try {
            if (fs.existsSync(JSON_BACKUP)) {
                return JSON.parse(fs.readFileSync(JSON_BACKUP, 'utf8'));
            }
        } catch (e) {}
        return [];
    },

    getUserByEmail: (email) => {
        if (!email) return null;
        const normalized = email.trim().toLowerCase();

        if (useSqlite && sqliteDb) {
            try {
                const stmt = sqliteDb.prepare('SELECT id, email, password, role, created_at as createdAt FROM users WHERE lower(email) = ? LIMIT 1');
                const row = stmt.get(normalized);
                return row || null;
            } catch (err) {
                console.error('[Auth DB] Error querying user by email in SQLite:', err.message);
            }
        }
        // Fallback
        const users = authDb.getAllUsers();
        return users.find(u => u.email.toLowerCase() === normalized) || null;
    },

    insertUser: (user) => {
        const normalizedEmail = user.email.trim().toLowerCase();
        const createdAt = user.createdAt || new Date().toISOString();

        if (useSqlite && sqliteDb) {
            try {
                const stmt = sqliteDb.prepare(`
                    INSERT INTO users (id, email, password, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                `);
                stmt.run(
                    String(user.id),
                    normalizedEmail,
                    user.password,
                    user.role || 'viewer',
                    createdAt
                );
            } catch (err) {
                if (err.message && err.message.includes('UNIQUE constraint failed')) {
                    throw new Error('User already exists');
                }
                throw err;
            }
        }

        // Always update JSON backup for durability
        const all = authDb.getAllUsers();
        if (!all.some(u => u.id === user.id)) {
            all.push({
                id: String(user.id),
                email: normalizedEmail,
                password: user.password,
                role: user.role || 'viewer',
                createdAt
            });
            syncJsonBackup(all);
        }

        return {
            id: String(user.id),
            email: normalizedEmail,
            role: user.role || 'viewer',
            createdAt
        };
    }
};

module.exports = authDb;
