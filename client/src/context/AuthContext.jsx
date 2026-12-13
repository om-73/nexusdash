import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { api, deleteFile, setAuthReadyWaiter } from '../services/api';

const AuthContext = createContext();

export const useAuth = () => useContext(AuthContext);

// Fast JWT parser without external dependency
const parseJwt = (token) => {
    try {
        if (!token) return null;
        const base64Url = token.split('.')[1];
        if (!base64Url) return null;
        const base64 = base64Url.replace(/-/g, '+').replace(/_/g, '/');
        const jsonPayload = decodeURIComponent(window.atob(base64).split('').map(function (c) {
            return '%' + ('00' + c.charCodeAt(0).toString(16)).slice(-2);
        }).join(''));
        return JSON.parse(jsonPayload);
    } catch (e) {
        return null;
    }
};

// Check token synchronously on script evaluation for 0ms initial render delay
const getInitialAuth = () => {
    try {
        const savedToken = localStorage.getItem('token');
        if (savedToken) {
            const decoded = parseJwt(savedToken);
            if (decoded && decoded.exp * 1000 > Date.now()) {
                api.defaults.headers.common['Authorization'] = `Bearer ${savedToken}`;
                return { token: savedToken, user: decoded, isValid: true };
            }
        }
    } catch (e) {
        console.warn('Error reading stored auth:', e);
    }
    return { token: null, user: null, isValid: false };
};

// Deduplicate concurrent auto-logins (e.g. from React StrictMode)
let inFlightLoginPromise = null;

export const AuthProvider = ({ children }) => {
    const initialAuth = React.useMemo(() => getInitialAuth(), []);
    // Optimistically allow UI shell to render immediately even while backend wakes up on Render free tier
    const [user, setUser] = useState(
        initialAuth.user || { id: 'pending', email: 'admin@nexusdash.com', role: 'admin', isPending: true }
    );
    const [token, setToken] = useState(initialAuth.token);
    const [loading, setLoading] = useState(false);
    const [backendStatus, setBackendStatus] = useState(initialAuth.isValid ? 'ready' : 'connecting');
    const [error, setError] = useState(null);

    const login = useCallback(async (email, password) => {
        try {
            const res = await api.post('/auth/login', { email, password });
            const { token: newToken, user: newUser } = res.data;

            localStorage.setItem('token', newToken);
            setToken(newToken);
            setUser(newUser);
            setBackendStatus('ready');
            api.defaults.headers.common['Authorization'] = `Bearer ${newToken}`;
            setError(null);
            return true;
        } catch (err) {
            console.error(err);
            throw err;
        }
    }, []);

    const performAutoLogin = useCallback(async () => {
        if (inFlightLoginPromise) return inFlightLoginPromise;
        setBackendStatus('connecting');
        setError(null);
        inFlightLoginPromise = (async () => {
            try {
                await login('admin@nexusdash.com', 'admin123');
                setError(null);
                setBackendStatus('ready');
            } catch (err) {
                console.error("Auto-login failed:", err);
                setBackendStatus('error');
                setError("Failed to connect to the server. Please check your connection or try again.");
            } finally {
                setLoading(false);
                inFlightLoginPromise = null;
            }
        })();
        return inFlightLoginPromise;
    }, [login]);

    useEffect(() => {
        // Wire waiter into Axios so any user action taken during Render wakeup cleanly waits for token
        setAuthReadyWaiter(() => inFlightLoginPromise);

        if (!initialAuth.isValid) {
            performAutoLogin();
        }

        return () => setAuthReadyWaiter(null);
    }, [initialAuth.isValid, performAutoLogin]);

    const register = async (email, password) => {
        await api.post('/auth/register', { email, password });
        return true;
    };

    const logout = () => {
        const activeFile = sessionStorage.getItem('active_session_file');
        if (activeFile) {
            deleteFile(activeFile).catch(() => {});
            sessionStorage.removeItem('active_session_file');
        }
        localStorage.removeItem('token');
        setToken(null);
        setUser(null);
        delete api.defaults.headers.common['Authorization'];
    };

    return (
        <AuthContext.Provider value={{
            user,
            token,
            hasToken: !!token,
            backendStatus,
            retryConnection: performAutoLogin,
            error,
            login,
            register,
            logout,
            loading,
            isAuthenticated: !!user
        }}>
            {children}
        </AuthContext.Provider>
    );
};
