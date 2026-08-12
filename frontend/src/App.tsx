import React, { useState, useEffect, useRef } from 'react';
import { marked } from 'marked';
import hljs from 'highlight.js';

marked.setOptions({
  breaks: true,
  gfm: true
});

// Backend endpoint configuration
const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

interface Source {
  text: string;
  filename: string;
  document_id: string;
  chunk_index: number;
  score: number;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  sources?: Source[];
  streaming?: boolean;
}

interface Session {
  id: string;
  session_id?: string;
  last_message: string;
  created_at: string;
  updated_at: string;
  title?: string;
}

interface Document {
  id: string;
  filename: string;
  size_bytes: number;
  status: 'processing' | 'completed' | 'failed';
  total_chunks: number;
  uploaded_at: string;
  error_message: string | null;
}

// Custom CodeBlock component with Copy to clipboard functionality and highlight.js syntax highlighting
function CodeBlock({ code, lang }: { code: string; lang: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code.trim());
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy code:', err);
    }
  };

  const getHighlightedCode = () => {
    try {
      if (lang && hljs.getLanguage(lang)) {
        return hljs.highlight(code, { language: lang }).value;
      }
      return hljs.highlightAuto(code).value;
    } catch (e) {
      return code
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }
  };

  return (
    <div className="code-block-wrapper">
      <div className="code-block-header">
        <span className="code-block-lang">{lang}</span>
        <button className="code-copy-btn" onClick={handleCopy}>
          {copied ? (
            <>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ color: 'var(--status-success)', marginRight: '4px' }}>
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
              Copied!
            </>
          ) : (
            <>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ marginRight: '4px' }}>
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              Copy
            </>
          )}
        </button>
      </div>
      <pre className="code-pre hljs">
        <code className={`language-${lang}`} dangerouslySetInnerHTML={{ __html: getHighlightedCode() }} />
      </pre>
    </div>
  );
}

// Helper to parse thinking content wrapped in <think>...</think>
function parseThinkingContent(content: string): { prefix: string; thinking: string; answer: string; isThinkingActive: boolean } {
  const thinkStartTag = '<think>';
  const thinkEndTag = '</think>';

  const startIndex = content.indexOf(thinkStartTag);
  if (startIndex === -1) {
    return { prefix: '', thinking: '', answer: content, isThinkingActive: false };
  }

  const prefix = content.slice(0, startIndex);
  const endIndex = content.indexOf(thinkEndTag);
  if (endIndex === -1) {
    // The think block started but hasn't ended yet
    const thinking = content.slice(startIndex + thinkStartTag.length);
    return { prefix, thinking, answer: '', isThinkingActive: true };
  }

  // The think block is complete
  const thinking = content.slice(startIndex + thinkStartTag.length, endIndex);
  const answer = content.slice(endIndex + thinkEndTag.length);
  return { prefix, thinking, answer, isThinkingActive: false };
}

// Collapsible block to show the thinking process of models like DeepSeek or Gemini Thinking
function ThinkingBlock({ thinking, isActive }: { thinking: string; isActive: boolean }) {
  const [collapsed, setCollapsed] = useState(true);

  if (!thinking && !isActive) return null;

  return (
    <div className={`thinking-block ${isActive ? 'active' : ''} ${collapsed ? 'collapsed' : ''}`}>
      <div className="thinking-header" onClick={() => setCollapsed(!collapsed)}>
        <div className="thinking-header-left">
          <svg className="thinking-brain-icon" viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" strokeWidth="2" fill="none">
            <path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96-.44 2.5 2.5 0 0 1 0-3.12 3 3 0 0 1 0-4.88 2.5 2.5 0 0 1 0-3.12A2.5 2.5 0 0 1 9.5 2z"/>
            <path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96-.44 2.5 2.5 0 0 0 0-3.12 3 3 0 0 0 0-4.88 2.5 2.5 0 0 0 0-3.12A2.5 2.5 0 0 0 14.5 2z"/>
          </svg>
          <span className="thinking-title">
            {isActive ? 'Thinking' : 'Thought process'}
          </span>
          {isActive && (
            <div className="thinking-loader">
              <span className="dot"></span>
              <span className="dot"></span>
              <span className="dot"></span>
            </div>
          )}
        </div>
        <span className="thinking-toggle-btn">
          {collapsed ? (
            <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" strokeWidth="2.5" fill="none">
              <polyline points="6 9 12 15 18 9"></polyline>
            </svg>
          ) : (
            <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" strokeWidth="2.5" fill="none">
              <polyline points="18 15 12 9 6 15"></polyline>
            </svg>
          )}
        </span>
      </div>
      {!collapsed && (
        <div className="thinking-body">
          {thinking}
          {isActive && <span className="streaming-cursor"></span>}
        </div>
      )}
    </div>
  );
}

// Markdown parsing component splitting code segments and using github-markdown style
function MarkdownMessage({ content }: { content: string }) {
  const segments: Array<{ type: 'markdown' | 'code'; content: string; lang?: string }> = [];
  const regex = /```(\w*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;
  
  while ((match = regex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: 'markdown',
        content: content.slice(lastIndex, match.index)
      });
    }
    segments.push({
      type: 'code',
      lang: match[1] || 'code',
      content: match[2]
    });
    lastIndex = regex.lastIndex;
  }
  
  if (lastIndex < content.length) {
    segments.push({
      type: 'markdown',
      content: content.slice(lastIndex)
    });
  }

  if (segments.length === 0) {
    segments.push({ type: 'markdown', content });
  }

  return (
    <div className="markdown-body">
      {segments.map((seg, idx) => {
        if (seg.type === 'code') {
          return <CodeBlock key={idx} code={seg.content} lang={seg.lang || 'code'} />;
        } else {
          const html = String(marked.parse(seg.content));
          return <div key={idx} dangerouslySetInnerHTML={{ __html: html }} />;
        }
      })}
    </div>
  );
}

// Copy Action for full bubble message
function MessageActions({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text.trim());
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error(err);
    }
  };
  return (
    <div className="message-actions">
      <button className="msg-action-btn" onClick={handleCopy} title="Copy response text">
        {copied ? (
          <>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ color: 'var(--status-success)', marginRight: '4px' }}>
              <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
            <span>Copied</span>
          </>
        ) : (
          <>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ marginRight: '4px' }}>
              <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
            <span>Copy</span>
          </>
        )}
      </button>
    </div>
  );
}


export default function App() {
  const [activeTab, setActiveTab] = useState<'chat' | 'knowledge' | 'profile'>('chat');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputText, setInputText] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  
  // Knowledge Base State
  const [documents, setDocuments] = useState<Document[]>([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<{ type: 'success' | 'error' | 'info'; text: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  
  // System Health
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesListRef = useRef<HTMLDivElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const [editingMessageIdx, setEditingMessageIdx] = useState<number | null>(null);
  const [editingText, setEditingText] = useState('');
  const [modelSelectorOpen, setModelSelectorOpen] = useState(false);

  // Custom Confirmation Modal & Toast state
  const [toast, setToast] = useState<{ type: 'success' | 'error' | 'info'; text: string } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<{ type: 'document' | 'session'; id: string; name: string } | null>(null);

  // Editing Chat Title State
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');

  const showToast = (type: 'success' | 'error' | 'info', text: string) => {
    setToast({ type, text });
    setTimeout(() => {
      setToast(null);
    }, 4000);
  };


  // Authentication State
  const [token, setToken] = useState<string | null>(localStorage.getItem('token'));
  const [username, setUsername] = useState<string | null>(localStorage.getItem('username')); // Maps to email internally
  const [fullname, setFullname] = useState<string | null>(localStorage.getItem('fullname'));
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login');
  
  const [authEmail, setAuthEmail] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authConfirmPassword, setAuthConfirmPassword] = useState('');
  const [authFullname, setAuthFullname] = useState('');
  const [authError, setAuthError] = useState('');
  const [authLoading, setAuthLoading] = useState(false);

  // User Profile Settings State
  const [profileFullname, setProfileFullname] = useState('');
  const [profileCurrentPassword, setProfileCurrentPassword] = useState('');
  const [profileNewPassword, setProfileNewPassword] = useState('');
  const [profileConfirmPassword, setProfileConfirmPassword] = useState('');
  const [profileError, setProfileError] = useState('');
  const [profileLoading, setProfileLoading] = useState(false);
  const [llmMode, setLlmMode] = useState<'local' | 'nvidia' | 'gemini'>('local');

  const handleOpenProfilePage = () => {
    setProfileFullname(fullname || '');
    setProfileCurrentPassword('');
    setProfileNewPassword('');
    setProfileConfirmPassword('');
    setProfileError('');
    setActiveTab('profile');
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('username');
    localStorage.removeItem('fullname');
    setToken(null);
    setUsername(null);
    setFullname(null);
    setSessions([]);
    setMessages([]);
    setCurrentSessionId(null);
  };

  const verifyToken = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/me`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setUsername(data.email);
        setFullname(data.fullname);
        localStorage.setItem('username', data.email);
        localStorage.setItem('fullname', data.fullname);
      } else {
        handleLogout();
      }
    } catch {
      // Don't force logout on simple offline/network errors
    }
  };

  useEffect(() => {
    if (token) {
      verifyToken();
    }
  }, [token]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    
    if (!authEmail.trim() || !authPassword.trim() || (authMode === 'register' && !authFullname.trim())) {
      setAuthError('Please fill in all fields.');
      return;
    }
    
    if (authMode === 'register' && authPassword !== authConfirmPassword) {
      setAuthError('Passwords do not match.');
      return;
    }
    
    setAuthLoading(true);
    
    try {
      if (authMode === 'login') {
        const res = await fetch(`${BACKEND_URL}/api/login`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: authEmail.trim(), password: authPassword.trim() })
        });
        
        if (res.ok) {
          const data = await res.json();
          localStorage.setItem('token', data.access_token);
          localStorage.setItem('username', data.email);
          localStorage.setItem('fullname', data.fullname);
          setToken(data.access_token);
          setUsername(data.email);
          setFullname(data.fullname);
          setAuthEmail('');
          setAuthPassword('');
          showToast('success', `Welcome back, ${data.fullname}!`);
        } else {
          const data = await res.json();
          setAuthError(data.detail || 'Invalid email or password.');
        }
      } else {
        const res = await fetch(`${BACKEND_URL}/api/register`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ 
            email: authEmail.trim(), 
            password: authPassword.trim(),
            fullname: authFullname.trim()
          })
        });
        
        if (res.ok) {
          showToast('success', 'Registration successful! Please sign in.');
          setAuthMode('login');
          setAuthFullname('');
          setAuthPassword('');
          setAuthConfirmPassword('');
        } else {
          const data = await res.json();
          setAuthError(data.detail || 'Registration failed.');
        }
      }
    } catch (err) {
      console.error(err);
      setAuthError('Network error. Check backend status.');
    } finally {
      setAuthLoading(false);
    }
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setProfileError('');
    
    if (!profileFullname.trim()) {
      setProfileError('Full Name is required.');
      return;
    }
    
    const payload: any = {
      fullname: profileFullname.trim()
    };
    
    if (profileNewPassword) {
      if (!profileCurrentPassword) {
        setProfileError('Current password is required to set a new password.');
        return;
      }
      if (profileNewPassword !== profileConfirmPassword) {
        setProfileError('New passwords do not match.');
        return;
      }
      if (profileNewPassword.length < 6) {
        setProfileError('New password must be at least 6 characters long.');
        return;
      }
      payload.current_password = profileCurrentPassword;
      payload.new_password = profileNewPassword;
    }
    
    setProfileLoading(true);
    
    try {
      const res = await fetch(`${BACKEND_URL}/api/users/profile`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify(payload)
      });
      
      if (res.ok) {
        showToast('success', 'Profile updated successfully.');
        setFullname(profileFullname.trim());
        localStorage.setItem('fullname', profileFullname.trim());
      } else {
        const data = await res.json();
        setProfileError(data.detail || 'Failed to update profile.');
      }
    } catch (err) {
      console.error('Profile update error:', err);
      setProfileError('Network error. Failed to update.');
    } finally {
      setProfileLoading(false);
    }
  };

  // Initial Fetches with automatic retries in case the backend is booting up
  useEffect(() => {
    if (!token) return;
    let retryCount = 0;
    const maxRetries = 6;

    const runInit = async () => {
      const success = await fetchSessions();
      fetchLlmConfig();
      if (!success && retryCount < maxRetries) {
        retryCount++;
        setTimeout(runInit, 1500); // Retry every 1.5 seconds
      }
    };

    runInit();
    fetchDocuments();
  }, [token]);

  // Poll document statuses if any file is indexing
  useEffect(() => {
    const hasProcessing = documents.some(doc => doc.status === 'processing');
    if (!hasProcessing) return;

    const interval = setInterval(() => {
      fetchDocuments();
    }, 4000);

    return () => clearInterval(interval);
  }, [documents]);

  // Keep chat scrolled to bottom only if user is already close to the bottom
  useEffect(() => {
    const list = messagesListRef.current;
    if (!list) return;

    const threshold = 150;
    const isNearBottom = list.scrollHeight - list.scrollTop - list.clientHeight <= threshold;

    const lastMessage = messages[messages.length - 1];
    const isUserLast = lastMessage && lastMessage.role === 'user';

    if (isNearBottom || isUserLast) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages]);

  // Auto-resize search text box
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  }, [inputText]);

  const fetchSessions = async () => {
    if (!token) return false;
    try {
      const res = await fetch(`${BACKEND_URL}/api/sessions`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setSessions(data);
        // Automatically select the most recent session if none is active
        if (data.length > 0 && !currentSessionId) {
          selectSession(data[0].id);
        }
        return true;
      }
    } catch (err) {
      console.error('Error fetching sessions:', err);
    }
    return false;
  };

  const fetchLlmConfig = async () => {
    if (!token) return;
    try {
      const res = await fetch(`${BACKEND_URL}/api/config`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        if (data.llm_mode) {
          setLlmMode(data.llm_mode);
        }
      }
    } catch (err) {
      console.error('Error fetching LLM config:', err);
    }
  };

  const fetchDocuments = async () => {
    if (!token) return;
    try {
      const res = await fetch(`${BACKEND_URL}/api/documents`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setDocuments(data);
      }
    } catch (err) {
      console.error('Error fetching documents:', err);
    }
  };

  const selectSession = async (id: string) => {
    if (!token) return;
    setCurrentSessionId(id);
    try {
      const res = await fetch(`${BACKEND_URL}/api/sessions/${id}`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setMessages(data.messages || []);
      }
    } catch (err) {
      console.error('Error loading session:', err);
    }
  };

  const createNewChat = () => {
    setCurrentSessionId(null);
    setMessages([]);
    setActiveTab('chat');
  };

  const handleSaveTitle = async (id: string) => {
    if (!editingTitle.trim()) {
      setEditingSessionId(null);
      return;
    }
    
    const originalSessions = [...sessions];
    
    // Optimistically update local session list
    setSessions(prev => prev.map(s => s.id === id ? { ...s, title: editingTitle.trim() } : s));
    setEditingSessionId(null);
    
    try {
      const res = await fetch(`${BACKEND_URL}/api/sessions/${id}`, {
        method: 'PATCH',
        headers: { 
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({ title: editingTitle.trim() })
      });
      
      if (!res.ok) {
        showToast('error', 'Failed to update chat title.');
        setSessions(originalSessions);
      }
    } catch (err) {
      console.error('Error saving title:', err);
      showToast('error', 'Network error. Title update failed.');
      setSessions(originalSessions);
    }
  };

  const deleteSessionTrigger = (id: string, name: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const cleanName = name && name.length > 40 ? name.substring(0, 40) + '...' : name;
    setConfirmDelete({
      type: 'session',
      id,
      name: cleanName || 'this conversation'
    });
  };

  // Standard HTTP Stream token generator
  const triggerChat = async (queryText: string, customMessagesHistory?: Message[]) => {
    if (isGenerating) return;
    setIsGenerating(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    // Use either custom history (for edits) or normal messages list
    const historyBase = customMessagesHistory || messages;

    // 1. Append User Message
    const userMsg: Message = {
      role: 'user',
      content: queryText,
      timestamp: new Date().toISOString()
    };
    
    const updatedMessages = [...historyBase, userMsg];
    setMessages(updatedMessages);

    // 2. Append Assistant streaming placeholder
    const assistantMsgPlaceholder: Message = {
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString(),
      sources: [],
      streaming: true
    };
    setMessages([...updatedMessages, assistantMsgPlaceholder]);

    try {
      const response = await fetch(`${BACKEND_URL}/api/chat`, {
        method: 'POST',
        signal: controller.signal,
        headers: { 
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({
          message: queryText,
          session_id: currentSessionId,
          llm_mode: llmMode
        })
      });

      if (!response.ok) {
        throw new Error('Server returned connection error');
      }

      if (!response.body) {
        throw new Error('API response body is empty');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let collectedSources: Source[] = [];
      let collectedText = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data: ')) continue;
          
          try {
            const rawJson = trimmed.slice(6);
            const data = JSON.parse(rawJson);

            if (data.type === 'sources') {
              collectedSources = data.sources;
              setMessages(prev => {
                const updated = [...prev];
                const last = updated[updated.length - 1];
                if (last && last.role === 'assistant') {
                  last.sources = collectedSources;
                }
                return updated;
              });
            } else if (data.type === 'token') {
              collectedText += data.token;
              setMessages(prev => {
                const updated = [...prev];
                const last = updated[updated.length - 1];
                if (last && last.role === 'assistant') {
                  last.content = collectedText;
                }
                return updated;
              });
            } else if (data.type === 'done') {
              if (data.session_id && !currentSessionId) {
                setCurrentSessionId(data.session_id);
              }
            }
          } catch (e) {
            console.error('Failed to parse line json:', trimmed, e);
          }
        }
      }

      // Mark generation complete
      setMessages(prev => {
        const updated = [...prev];
        const last = updated[updated.length - 1];
        if (last && last.role === 'assistant') {
          last.streaming = false;
        }
        return updated;
      });
      fetchSessions();

    } catch (err: any) {
      if (err.name === 'AbortError') {
        console.log('Chat generation was aborted by the user');
        return;
      }
      console.error('Error during query:', err);
      setMessages(prev => {
        const updated = [...prev];
        const last = updated[updated.length - 1];
        if (last && last.role === 'assistant') {
          last.content = 'Error: Failed to retrieve data from local Qwen model. Please verify Docker resources.';
          last.streaming = false;
        }
        return updated;
      });
    } finally {
      setIsGenerating(false);
      abortControllerRef.current = null;
    }
  };

  const handleStopGeneration = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsGenerating(false);
    setMessages(prev => {
      const updated = [...prev];
      const last = updated[updated.length - 1];
      if (last && last.role === 'assistant') {
        last.streaming = false;
      }
      return updated;
    });
  };

  const handleStartEdit = (idx: number) => {
    setEditingMessageIdx(idx);
    setEditingText(messages[idx].content);
  };

  const handleCancelEdit = () => {
    setEditingMessageIdx(null);
    setEditingText('');
  };

  const handleSaveEdit = async (idx: number) => {
    if (!editingText.trim()) return;
    setEditingMessageIdx(null);

    if (currentSessionId) {
      try {
        await fetch(`${BACKEND_URL}/api/sessions/${currentSessionId}/truncate`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${token}`
          },
          body: JSON.stringify({ message_index: idx })
        });
      } catch (err) {
        console.error('Error truncating session history:', err);
      }
    }

    const historyBase = messages.slice(0, idx);
    const query = editingText;
    setEditingText('');

    triggerChat(query, historyBase);
  };

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputText.trim() || isGenerating) return;
    const query = inputText;
    setInputText('');
    triggerChat(query);
  };

  const handleTextareaKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (inputText.trim() && !isGenerating) {
        const query = inputText;
        setInputText('');
        triggerChat(query);
      }
    }
  };

  const handleSuggestionClick = (prompt: string) => {
    triggerChat(prompt);
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    const file = files[0];
    setIsUploading(true);
    setUploadStatus({ type: 'info', text: `Indexing "${file.name}"...` });
    showToast('info', `Indexing "${file.name}"...`);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${BACKEND_URL}/api/upload`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${token}` },
        body: formData
      });

      if (res.ok) {
        showToast('success', `"${file.name}" indexed successfully!`);
        fetchDocuments();
        setTimeout(() => setUploadStatus(null), 1000);
      } else {
        const data = await res.json();
        showToast('error', `Failed: ${data.detail || 'Unknown error'}`);
        setUploadStatus({ type: 'error', text: `Failed: ${data.detail || 'Unknown error'}` });
      }
    } catch {
      showToast('error', 'Upload failed. Check server connection.');
      setUploadStatus({ type: 'error', text: 'Upload failed.' });
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const deleteDocumentTrigger = (id: string, name: string) => {
    setConfirmDelete({
      type: 'document',
      id,
      name
    });
  };

  const handleConfirmDelete = async () => {
    if (!confirmDelete) return;
    const { type, id, name } = confirmDelete;
    setConfirmDelete(null);

    try {
      if (type === 'session') {
        const res = await fetch(`${BACKEND_URL}/api/sessions/${id}`, { 
          method: 'DELETE',
          headers: { 'Authorization': `Bearer ${token}` }
        });
        if (res.ok) {
          setSessions(prev => prev.filter(s => s.id !== id));
          if (currentSessionId === id) {
            createNewChat();
          }
          showToast('success', 'Conversation history deleted.');
        } else {
          showToast('error', 'Failed to delete conversation.');
        }
      } else if (type === 'document') {
        const res = await fetch(`${BACKEND_URL}/api/documents/${id}`, { 
          method: 'DELETE',
          headers: { 'Authorization': `Bearer ${token}` }
        });
        if (res.ok) {
          setDocuments(prev => prev.filter(doc => doc.id !== id));
          showToast('success', `"${name}" removed from knowledge base.`);
        } else {
          showToast('error', 'Failed to delete document.');
        }
      }
    } catch (err) {
      console.error('Delete error:', err);
      showToast('error', 'Network error. Action failed.');
    }
  };

  const formatSize = (bytes: number) => {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  if (!token) {
    return (
      <div className="auth-container">
        <div className="auth-box">
          <div className="auth-header">
            <div className="auth-logo">H4X</div>
            <p className="auth-subtitle">Qwen Local RAG Assistant</p>
          </div>
          
          <h2 className="auth-title">
            {authMode === 'login' ? 'Welcome Back' : 'Create Account'}
          </h2>
          
          <form onSubmit={handleAuthSubmit} className="auth-form">
            {authError && <div className="auth-error-alert">{authError}</div>}
            
            {authMode === 'register' && (
              <div className="auth-field">
                <label className="auth-label">Full Name</label>
                <input 
                  type="text" 
                  className="auth-input" 
                  placeholder="Enter full name"
                  value={authFullname}
                  onChange={(e) => setAuthFullname(e.target.value)}
                  required
                  disabled={authLoading}
                />
              </div>
            )}
            
            <div className="auth-field">
              <label className="auth-label">Email</label>
              <input 
                type="email" 
                className="auth-input" 
                placeholder="Enter email address"
                value={authEmail}
                onChange={(e) => setAuthEmail(e.target.value)}
                required
                disabled={authLoading}
              />
            </div>
            
            <div className="auth-field">
              <label className="auth-label">Password</label>
              <input 
                type="password" 
                className="auth-input" 
                placeholder="Enter password"
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                required
                disabled={authLoading}
              />
            </div>
            
            {authMode === 'register' && (
              <div className="auth-field">
                <label className="auth-label">Confirm Password</label>
                <input 
                  type="password" 
                  className="auth-input" 
                  placeholder="Confirm password"
                  value={authConfirmPassword}
                  onChange={(e) => setAuthConfirmPassword(e.target.value)}
                  required
                  disabled={authLoading}
                />
              </div>
            )}
            
            <button type="submit" className="auth-submit-btn" disabled={authLoading}>
              {authLoading ? (
                <div className="auth-btn-spinner-container">
                  <span className="auth-spinner"></span>
                  <span>Please wait...</span>
                </div>
              ) : (
                authMode === 'login' ? 'Sign In' : 'Sign Up'
              )}
            </button>
          </form>
          
          <div className="auth-toggle">
            {authMode === 'login' ? (
              <span>
                Don't have an account?{' '}
                <button className="auth-toggle-btn" onClick={() => { setAuthMode('register'); setAuthError(''); }} disabled={authLoading}>
                  Sign Up
                </button>
              </span>
            ) : (
              <span>
                Already have an account?{' '}
                <button className="auth-toggle-btn" onClick={() => { setAuthMode('login'); setAuthError(''); }} disabled={authLoading}>
                  Sign In
                </button>
              </span>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-container">
      {/* Sidebar Panel */}
      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-header">
          <div className="brand-logo">H4X</div>
        </div>

        <button className="new-chat-btn" onClick={createNewChat}>
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <line x1="12" y1="5" x2="12" y2="19"></line>
            <line x1="5" y1="12" x2="19" y2="12"></line>
          </svg>
          New Chat
        </button>

        <nav className="sidebar-nav">
          <button 
            className={`nav-item ${activeTab === 'chat' ? 'active' : ''}`}
            onClick={() => setActiveTab('chat')}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
            </svg>
            Chat Assistant
          </button>
          
          <button 
            className={`nav-item ${activeTab === 'knowledge' ? 'active' : ''}`}
            onClick={() => setActiveTab('knowledge')}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path>
              <rect x="2" y="3" width="20" height="14" rx="2" fill="none"></rect>
              <line x1="2" y1="10" x2="22" y2="10"></line>
            </svg>
            Knowledge Base
          </button>
        </nav>

        {/* Conversation List */}
        <div className="sessions-section">
          <h2 className="sessions-title">Conversations</h2>
          <div className="sessions-list">
            {sessions.map(session => (
              <div 
                key={session.id} 
                className={`session-item ${currentSessionId === session.id ? 'active' : ''}`}
                onClick={() => {
                  if (editingSessionId !== session.id) {
                    selectSession(session.id);
                  }
                }}
              >
                {editingSessionId === session.id ? (
                  <input
                    type="text"
                    className="edit-title-input"
                    value={editingTitle}
                    onChange={(e) => setEditingTitle(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        handleSaveTitle(session.id);
                      } else if (e.key === 'Escape') {
                        setEditingSessionId(null);
                      }
                    }}
                    onBlur={() => handleSaveTitle(session.id)}
                    autoFocus
                    onClick={(e) => e.stopPropagation()}
                  />
                ) : (
                  <span className="session-name" title={session.title || session.last_message}>
                    {session.title || session.last_message || 'New Chat'}
                  </span>
                )}
                
                <div className="session-actions" onClick={(e) => e.stopPropagation()}>
                  {editingSessionId !== session.id && (
                    <button 
                      className="edit-session-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingSessionId(session.id);
                        setEditingTitle(session.title || session.last_message || 'New Chat');
                      }}
                      title="Edit chat title"
                    >
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                        <path d="M18.5 2.5a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                      </svg>
                    </button>
                  )}
                  
                  <button 
                    className="delete-session-btn"
                    onClick={(e) => deleteSessionTrigger(session.id, session.title || session.last_message, e)}
                    title="Delete chat"
                  >
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <polyline points="3 6 5 6 21 6"></polyline>
                      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                    </svg>
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* User Profile Footer */}
        <div className="sidebar-footer" onClick={handleOpenProfilePage}>
          <div className="user-profile-info">
            <div className="user-avatar">
              {fullname ? fullname.split(' ').map((n: string) => n[0]).join('').substring(0, 2).toUpperCase() : (username ? username[0].toUpperCase() : 'U')}
            </div>
            <div className="user-details">
              <span className="user-fullname">{fullname || username}</span>
              <span className="user-username-sub">Account Settings</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Chat Frame */}
      <main className="main-panel">
        <header className="panel-header">
          <div className="header-left">
            <button 
              className="sidebar-toggle-btn" 
              onClick={() => setSidebarOpen(!sidebarOpen)}
              title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <rect x="3" y="3" width="18" height="18" rx="2" fill="none"></rect>
                <line x1="9" y1="3" x2="9" y2="21"></line>
              </svg>
            </button>
            <div className="panel-title">
              {activeTab === 'chat' ? 'Qwen RAG Assistant' : activeTab === 'knowledge' ? 'Knowledge Manager & Ingest' : 'Account & Profile Settings'}
            </div>
          </div>

          {activeTab === 'chat' && (
            <div className="model-selector-dropdown-wrapper">
              <button className="model-selector-trigger" onClick={() => setModelSelectorOpen(!modelSelectorOpen)}>
                <span className="model-selector-trigger-text">
                  {llmMode === 'local' ? 'Local Qwen 0.5B' : llmMode === 'nvidia' ? 'NVIDIA Step-3.7' : 'Gemini 3.5 Flash'}
                </span>
                <svg className="model-selector-chevron" viewBox="0 0 24 24" width="12" height="12" stroke="currentColor" strokeWidth="2.5" fill="none">
                  <polyline points="6 9 12 15 18 9"></polyline>
                </svg>
              </button>
              {modelSelectorOpen && (
                <>
                  <div className="model-selector-backdrop" onClick={() => setModelSelectorOpen(false)} />
                  <div className="model-selector-menu">
                    <button 
                      className={`model-selector-item ${llmMode === 'local' ? 'active' : ''}`}
                      onClick={() => { setLlmMode('local'); setModelSelectorOpen(false); }}
                    >
                      <span className="item-icon">⚡</span>
                      <div className="item-details">
                        <span className="item-title">Local Qwen</span>
                        <span className="item-desc">Fast, offline, 100% private 0.5B model</span>
                      </div>
                    </button>
                    <button 
                      className={`model-selector-item ${llmMode === 'nvidia' ? 'active' : ''}`}
                      onClick={() => { setLlmMode('nvidia'); setModelSelectorOpen(false); }}
                    >
                      <span className="item-icon">🚀</span>
                      <div className="item-details">
                        <span className="item-title">NVIDIA Step-3.7</span>
                        <span className="item-desc">High-fidelity cloud API model</span>
                      </div>
                    </button>
                    <button 
                      className={`model-selector-item ${llmMode === 'gemini' ? 'active' : ''}`}
                      onClick={() => { setLlmMode('gemini'); setModelSelectorOpen(false); }}
                    >
                      <span className="item-icon">🤖</span>
                      <div className="item-details">
                        <span className="item-title">Gemini 3.5 Flash</span>
                        <span className="item-desc">Google state-of-the-art model</span>
                      </div>
                    </button>
                  </div>
                </>
              )}
            </div>
          )}
        </header>

        {activeTab === 'chat' && (
          <div className="chat-container">
            {/* Messages Feed */}
            <div className="messages-list" ref={messagesListRef}>
              {messages.length === 0 ? (
                <div className="empty-state-container">
                  <h2 className="welcome-title">How can I help you today?</h2>
                  
                  <div className="suggestions-grid">
                    <div className="suggestion-card" onClick={() => handleSuggestionClick("Summarize my uploaded PDF files")}>
                      <div className="suggestion-card-title">Summarize key points</div>
                      <div className="suggestion-card-desc">Review your uploaded PDF documents.</div>
                    </div>
                    <div className="suggestion-card" onClick={() => handleSuggestionClick("Search for files and list their summaries")}>
                      <div className="suggestion-card-title">Inspect documents</div>
                      <div className="suggestion-card-desc">Show parsed contents and vector dimensions.</div>
                    </div>
                    <div className="suggestion-card" onClick={() => handleSuggestionClick("Analyze rows in my uploaded CSV file")}>
                      <div className="suggestion-card-title">Spreadsheet insights</div>
                      <div className="suggestion-card-desc">Break down tabular rows and values.</div>
                    </div>
                    <div className="suggestion-card" onClick={() => handleSuggestionClick("Check context logs for warnings or errors")}>
                      <div className="suggestion-card-title">Inspect log trends</div>
                      <div className="suggestion-card-desc">Find errors or events in loaded log texts.</div>
                    </div>
                  </div>
                </div>
              ) : (
                messages.map((msg, idx) => (
                  <div key={idx} className={`message-row ${msg.role}`}>
                    <div className="message-content-wrapper">
                      <div className="message-avatar">
                        {msg.role === 'user' ? 'U' : 'AI'}
                      </div>
                      <div className="message-bubble">
                        <div style={{ position: 'relative' }}>
                          {(() => {
                            if (msg.role === 'user') {
                              if (editingMessageIdx === idx) {
                                return (
                                  <div className="edit-textarea-container">
                                    <textarea
                                      className="edit-textarea"
                                      value={editingText}
                                      onChange={(e) => setEditingText(e.target.value)}
                                    />
                                    <div className="edit-buttons">
                                      <button className="edit-save-btn" onClick={() => handleSaveEdit(idx)}>Save & Submit</button>
                                      <button className="edit-cancel-btn" onClick={handleCancelEdit}>Cancel</button>
                                    </div>
                                  </div>
                                );
                              }
                              return (
                                <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap' }}>
                                  <MarkdownMessage content={msg.content} />
                                  {msg.streaming && <span className="streaming-cursor"></span>}
                                  {!isGenerating && (
                                    <button className="edit-message-btn" onClick={() => handleStartEdit(idx)} title="Edit prompt">
                                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                                        <path d="M12 20h9"></path>
                                        <path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path>
                                      </svg>
                                    </button>
                                  )}
                                </div>
                              );
                            }
                            const { prefix, thinking, answer, isThinkingActive } = parseThinkingContent(msg.content);
                            return (
                              <>
                                {prefix && <MarkdownMessage content={prefix} />}
                                {(thinking || isThinkingActive) && (
                                  <ThinkingBlock thinking={thinking} isActive={isThinkingActive && !!msg.streaming} />
                                )}
                                {answer && <MarkdownMessage content={answer} />}
                                {msg.streaming && !isThinkingActive && <span className="streaming-cursor"></span>}
                              </>
                            );
                          })()}
                        </div>
                        {msg.role === 'assistant' && !msg.streaming && (
                          <MessageActions text={msg.content} />
                        )}

                        {/* Perplexity-style Premium Grid for RAG references */}
                        {msg.role === 'assistant' && msg.sources && msg.sources.length > 0 && (
                          <div className="sources-grid">
                            {msg.sources.map((src, sIdx) => (
                              <div key={sIdx} className="source-card">
                                <div className="source-card-header">
                                  <span>[Source {sIdx + 1}]</span>
                                  <span className="source-card-score">{Math.round(src.score * 100)}% Match</span>
                                </div>
                                <div className="source-card-title">{src.filename} <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 400 }}>• Part {src.chunk_index + 1}</span></div>
                                
                                {/* Custom hover tooltip text preview */}
                                <div className="source-tooltip">
                                  <strong>Chunk context:</strong>
                                  <div style={{ marginTop: '5px', maxHeight: '120px', overflowY: 'auto' }}>
                                    "{src.text}"
                                  </div>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                ))
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* ChatGPT-style Floating Search capsule */}
            <div className="chat-input-container">
              <div style={{ width: '100%', maxWidth: '720px' }}>
                <form onSubmit={handleSend} className="chat-input-wrapper">
                  <div 
                    className="chat-input-file-trigger" 
                    onClick={() => fileInputRef.current?.click()}
                    title="Upload file to knowledge base"
                  >
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path>
                    </svg>
                  </div>
                  <textarea 
                    ref={textareaRef}
                    className="chat-textarea"
                    rows={1}
                    placeholder="Message Qwen RAG..."
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    onKeyDown={handleTextareaKeyDown}
                    disabled={isGenerating}
                  />
                  {isGenerating ? (
                    <button type="button" className="send-btn" onClick={handleStopGeneration} title="Stop generating">
                      <svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor">
                        <rect x="4" y="4" width="16" height="16" rx="1.5" ry="1.5"></rect>
                      </svg>
                    </button>
                  ) : (
                    <button type="submit" className="send-btn" disabled={!inputText.trim()}>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                        <line x1="12" y1="19" x2="12" y2="5"></line>
                        <polyline points="5 12 12 5 19 12"></polyline>
                      </svg>
                    </button>
                  )}
                </form>
                <div className="disclaimer-text">
                  Qwen RAG 0.5B runs locally. Review outputs for accuracy.
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'knowledge' && (
          /* Knowledge Base Tab */
          <div className="knowledge-container">
            <div className="kb-max-width">
              <div>
                <h2 className="kb-section-title">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                    <polyline points="17 8 12 3 7 8"></polyline>
                    <line x1="12" y1="3" x2="12" y2="15"></line>
                  </svg>
                  Feed Knowledge Data
                </h2>
                
                <div className="kb-grid">
                  <div>
                    <div className="upload-card" onClick={() => !isUploading && fileInputRef.current?.click()}>
                      <input 
                        type="file" 
                        className="file-input"
                        ref={fileInputRef}
                        onChange={handleFileUpload}
                        accept=".pdf,.csv,.txt,.md,.log"
                        disabled={isUploading}
                      />
                      <div className="upload-icon">
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                          <polyline points="14 2 14 8 20 8"></polyline>
                          <line x1="12" y1="18" x2="12" y2="12"></line>
                          <line x1="9" y1="15" x2="15" y2="15"></line>
                        </svg>
                      </div>
                      <div className="upload-title">Select Document File</div>
                      <div className="upload-subtitle">Supports PDF, CSV, TXT, MD, or LOG</div>
                      <button className="upload-btn" disabled={isUploading}>
                        {isUploading ? 'Uploading...' : 'Browse Local Files'}
                      </button>
                    </div>

                    {uploadStatus && (
                      <div className="status-container">
                        <div className={`status-bar ${uploadStatus.type}`}>
                          {uploadStatus.type === 'info' && <div className="spinner" style={{ marginRight: '6px' }} />}
                          <span>{uploadStatus.text}</span>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="info-card">
                    <h3 className="info-title">System Execution Flow</h3>
                    <div className="info-list">
                      <div className="info-item">
                        <div className="info-bullet">1</div>
                        <div>
                          <strong>Extraction:</strong> Splitting raw sheets (CSV) or pages (PDF) into overlapping chunks.
                        </div>
                      </div>
                      <div className="info-item">
                        <div className="info-bullet">2</div>
                        <div>
                          <strong>Vectorization:</strong> Locally mapping words to 384 dimensions using the BGE model.
                        </div>
                      </div>
                      <div className="info-item">
                        <div className="info-bullet">3</div>
                        <div>
                          <strong>Storage:</strong> Upserting coordinates in Qdrant for semantic match lookups.
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div>
                <h2 className="kb-section-title">Indexed Knowledge Index</h2>
                
                {/* Search Bar container */}
                <div className="search-container">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ color: 'var(--text-secondary)' }}>
                    <circle cx="11" cy="11" r="8"></circle>
                    <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                  </svg>
                  <input 
                    type="text" 
                    className="search-input" 
                    placeholder="Search indexed knowledge..." 
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                </div>

                <div className="docs-table-container">
                  {documents.length === 0 ? (
                    <div style={{ padding: '32px', textAlign: 'center', color: 'var(--text-muted)' }}>
                      No files uploaded. Feed document data to train the local RAG bot.
                    </div>
                  ) : (
                    <table className="docs-table">
                      <thead>
                        <tr>
                          <th>Filename</th>
                          <th>Size</th>
                          <th>Chunks</th>
                          <th>Indexed Date</th>
                          <th>Status</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {documents
                          .filter(doc => doc.filename.toLowerCase().includes(searchQuery.toLowerCase()))
                          .map((doc) => (
                            <tr key={doc.id}>
                              <td style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{doc.filename}</td>
                              <td>{formatSize(doc.size_bytes)}</td>
                              <td>{doc.total_chunks || '-'}</td>
                              <td>{new Date(doc.uploaded_at).toLocaleDateString()}</td>
                              <td>
                                <span className={`status-badge ${doc.status}`}>
                                  {doc.status === 'processing' && <div className="spinner" style={{ width: '10px', height: '10px', borderWidth: '1.2px', marginRight: '4px' }} />}
                                  {doc.status.toUpperCase()}
                                </span>
                              </td>
                              <td>
                                <button className="delete-doc-btn" onClick={() => deleteDocumentTrigger(doc.id, doc.filename)}>
                                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                    <polyline points="3 6 5 6 21 6"></polyline>
                                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                                  </svg>
                                </button>
                              </td>
                            </tr>
                          ))}
                        {documents.filter(doc => doc.filename.toLowerCase().includes(searchQuery.toLowerCase())).length === 0 && (
                          <tr>
                            <td colSpan={6} style={{ padding: '24px', textAlign: 'center', color: 'var(--text-muted)' }}>
                              No files matching "{searchQuery}"
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'profile' && (
          <div className="profile-page-container">
            <div className="profile-page-max-width">
              <div className="profile-page-card">
                <div className="profile-page-header">
                  <div className="profile-large-avatar">
                    {fullname ? fullname.split(' ').map((n: string) => n[0]).join('').substring(0, 2).toUpperCase() : (username ? username[0].toUpperCase() : 'U')}
                  </div>
                  <div className="profile-header-details">
                    <h2 className="profile-display-name">{fullname || username}</h2>
                    <p className="profile-display-email">{username}</p>
                  </div>
                </div>

                <form onSubmit={handleSaveProfile} className="profile-page-form">
                  {profileError && <div className="auth-error-alert" style={{ marginBottom: '16px' }}>{profileError}</div>}
                  
                  <div className="profile-form-section">
                    <h3 className="profile-form-section-title">Personal Details</h3>
                    <div className="auth-field">
                      <label className="auth-label">Full Name</label>
                      <input 
                        type="text" 
                        className="auth-input" 
                        value={profileFullname}
                        onChange={(e) => setProfileFullname(e.target.value)}
                        required
                        disabled={profileLoading}
                      />
                    </div>
                    
                    <div className="auth-field" style={{ marginTop: '12px' }}>
                      <label className="auth-label">Email Address</label>
                      <input 
                        type="email" 
                        className="auth-input" 
                        value={username || ''}
                        disabled
                        style={{ opacity: 0.6, cursor: 'not-allowed' }}
                      />
                    </div>
                  </div>

                  <div className="profile-form-section">
                    <h3 className="profile-form-section-title">Change Password</h3>
                    <div className="auth-field">
                      <label className="auth-label">Current Password</label>
                      <input 
                        type="password" 
                        className="auth-input" 
                        placeholder="Required to change password"
                        value={profileCurrentPassword}
                        onChange={(e) => setProfileCurrentPassword(e.target.value)}
                        disabled={profileLoading}
                      />
                    </div>
                    
                    <div className="auth-field">
                      <label className="auth-label">New Password</label>
                      <input 
                        type="password" 
                        className="auth-input" 
                        placeholder="At least 6 characters"
                        value={profileNewPassword}
                        onChange={(e) => setProfileNewPassword(e.target.value)}
                        disabled={profileLoading}
                      />
                    </div>
                    
                    <div className="auth-field">
                      <label className="auth-label">Confirm New Password</label>
                      <input 
                        type="password" 
                        className="auth-input" 
                        placeholder="Re-enter new password"
                        value={profileConfirmPassword}
                        onChange={(e) => setProfileConfirmPassword(e.target.value)}
                        disabled={profileLoading}
                      />
                    </div>
                  </div>

                  <div className="profile-page-actions">
                    <button type="submit" className="profile-save-btn" disabled={profileLoading}>
                      {profileLoading ? 'Saving Changes...' : 'Save Changes'}
                    </button>
                    <button type="button" className="profile-logout-btn" onClick={handleLogout} disabled={profileLoading}>
                      Log Out Account
                    </button>
                  </div>
                </form>
              </div>
            </div>
          </div>
        )}
      </main>
      {/* Toast Notifications */}
      {toast && (
        <div className="toast-container">
          <div className={`toast ${toast.type}`}>
            <div className={`toast-icon ${toast.type}`}>
              {toast.type === 'success' && (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
              )}
              {toast.type === 'error' && (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="12" y1="8" x2="12" y2="12"></line>
                  <line x1="12" y1="16" x2="12.01" y2="16"></line>
                </svg>
              )}
              {toast.type === 'info' && (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="12" y1="16" x2="12" y2="12"></line>
                  <line x1="12" y1="8" x2="12.01" y2="8"></line>
                </svg>
              )}
            </div>
            <span>{toast.text}</span>
          </div>
        </div>
      )}

      {/* Custom Confirmation Modal */}
      {confirmDelete && (
        <div className="modal-overlay" onClick={() => setConfirmDelete(null)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <h3 className="modal-title">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ color: 'var(--status-danger)' }}>
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
                <line x1="12" y1="9" x2="12" y2="13"></line>
                <line x1="12" y1="17" x2="12.01" y2="17"></line>
              </svg>
              Confirm Deletion
            </h3>
            <p className="modal-desc">
              Are you sure you want to delete <strong>"{confirmDelete.name}"</strong>? This action cannot be undone and will remove it completely.
            </p>
            <div className="modal-actions">
              <button className="modal-btn cancel" onClick={() => setConfirmDelete(null)}>Cancel</button>
              <button className="modal-btn danger" onClick={handleConfirmDelete}>Delete</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
