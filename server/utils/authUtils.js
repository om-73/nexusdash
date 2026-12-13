const fs = require('fs');
const path = require('path');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const authDb = require('./authDb');

const USERS_FILE = path.join(__dirname, '../models/users.json');
const JWT_SECRET = process.env.JWT_SECRET || 'super-secret-key-change-this';

// Password verification cache to avoid expensive bcryptjs compute on repeated logins
const passwordCache = new Map();

// Read users from persistent SQLite database (or fallback)
exports.getUsers = () => {
    return authDb.getAllUsers();
};

// Write users (backward compatibility)
exports.saveUsers = (users) => {
    try {
        fs.writeFileSync(USERS_FILE, JSON.stringify(users, null, 2));
    } catch (err) {
        console.warn('[Auth] saveUsers notice:', err.message);
    }
};

// Find user by email from persistent database
exports.findUserByEmail = (email) => {
    return authDb.getUserByEmail(email);
};

// Create user in persistent database
exports.createUser = async (email, password, role = 'viewer') => {
    const existing = authDb.getUserByEmail(email);
    if (existing) {
        throw new Error('User already exists');
    }

    const hashedPassword = await bcrypt.hash(password, 10);
    const newUser = {
        id: Date.now().toString(),
        email: email.trim().toLowerCase(),
        password: hashedPassword,
        role,
        createdAt: new Date().toISOString()
    };

    authDb.insertUser(newUser);

    // Warm password cache
    passwordCache.set(`${password}:${hashedPassword}`, true);
    return { id: newUser.id, email: newUser.email, role: newUser.role };
};

// Verify Password with fast cache lookup
exports.verifyPassword = async (password, hash) => {
    const cacheKey = `${password}:${hash}`;
    if (passwordCache.has(cacheKey)) {
        return passwordCache.get(cacheKey);
    }
    const isValid = await bcrypt.compare(password, hash);
    if (passwordCache.size > 200) {
        const firstKey = passwordCache.keys().next().value;
        passwordCache.delete(firstKey);
    }
    passwordCache.set(cacheKey, isValid);
    return isValid;
};

// Generate Token
exports.generateToken = (user) => {
    return jwt.sign(
        { id: user.id, email: user.email, role: user.role },
        JWT_SECRET,
        { expiresIn: '24h' }
    );
};

// Initialize Default User (For Demo/Ephemeral Env)
exports.initializeDefaultUser = async () => {
    try {
        const adminEmail = 'admin@nexusdash.com';
        const existing = authDb.getUserByEmail(adminEmail);

        if (!existing) {
            console.log('[Auth] Seeding default admin user into persistent SQLite database...');
            await exports.createUser(adminEmail, 'admin123', 'admin');
            console.log('[Auth] Default admin created: admin@nexusdash.com / admin123');
        } else {
            console.log('[Auth] Verified persistent admin account in database.');
        }
    } catch (err) {
        console.error('[Auth] Failed to seed default user:', err.message);
    }
};

