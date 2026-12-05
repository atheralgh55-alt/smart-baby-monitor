const systemState = {
    cameraActive: false,
    darkness: false,
    darknessState: "NORMAL", // NORMAL | WAITING | DARK_ALERT
    crying: false,
    childDetected: true,
    checkingPresence: false
};

let previousState = null;
let alertHistory = [];
let unreadAlertsCount = 0;
let refreshTimer = null;

// Update unread alert badge on the "Recent Alerts" tab button
function updateAlertsBadge() {
    const badge = document.getElementById("alerts-count-badge");
    const alertsNavBtn = document.getElementById("alerts-nav-button");

    if (!badge || !alertsNavBtn) {
        return;
    }

    if (unreadAlertsCount > 0) {
        badge.textContent = unreadAlertsCount > 99 ? "99+" : String(unreadAlertsCount);
        badge.hidden = false;
        alertsNavBtn.classList.add("has-unread");
    } else {
        badge.textContent = "0";
        badge.hidden = true;
        alertsNavBtn.classList.remove("has-unread");
    }
}

function clearUnreadAlerts() {
    unreadAlertsCount = 0;
    updateAlertsBadge();
}

// Navigation between pages
document.querySelectorAll(".nav-button").forEach(button => {
    button.addEventListener("click", () => {
        const pageName = button.dataset.page;

        document.querySelectorAll(".nav-button").forEach(item => {
            item.classList.remove("active");
        });

        document.querySelectorAll(".page-section").forEach(page => {
            page.classList.remove("active");
        });

        button.classList.add("active");
        document.getElementById(pageName + "-page").classList.add("active");

        if (pageName === "alerts") {
            clearUnreadAlerts();
        }
    });
});

// Update lighting card (alerts only on DARK_ALERT, not WAITING)
function updateDarkness() {
    const status = document.getElementById("darkness-status");
    const description = document.getElementById("darkness-description");
    const indicator = document.getElementById("darkness-indicator");

    if (systemState.darknessState === "DARK_ALERT") {
        status.textContent = "Dark Alert";
        description.textContent = "Prolonged low lighting detected.";
        indicator.className = "state-indicator alert";
    } else if (systemState.darknessState === "WAITING") {
        status.textContent = "Checking Lighting";
        description.textContent = "Temporary lighting drop detected; waiting to confirm.";
        indicator.className = "state-indicator warning";
    } else {
        status.textContent = "Normal";
        description.textContent = "Sufficient lighting detected.";
        indicator.className = "state-indicator normal";
    }
}

// Update crying card
function updateCrying() {
    const status = document.getElementById("crying-status");
    const description = document.getElementById("crying-description");
    const indicator = document.getElementById("crying-indicator");

    if (systemState.crying) {
        status.textContent = "Crying Detected";
        description.textContent = "A crying sound has been identified.";
        indicator.className = "state-indicator alert";
    } else {
        status.textContent = "No Crying Detected";
        description.textContent = "No crying sound has been identified.";
        indicator.className = "state-indicator normal";
    }
}

// Update child presence card
function updateChildPresence() {
    const status = document.getElementById("presence-status");
    const description = document.getElementById("presence-description");
    const indicator = document.getElementById("presence-indicator");

    if (systemState.checkingPresence) {
        status.textContent = "Checking";
        description.textContent = "Child presence is temporarily uncertain.";
        indicator.className = "state-indicator warning";
    } else if (systemState.childDetected) {
        status.textContent = "Detected";
        description.textContent = "The child is currently visible.";
        indicator.className = "state-indicator normal";
    } else {
        status.textContent = "Not Detected";
        description.textContent = "The child has not been detected for the required period.";
        indicator.className = "state-indicator alert";
    }
}

// Update active alert badges inside the main attention card
function renderActiveAlertBadges() {
    const banner = document.getElementById("active-alerts-banner");
    banner.innerHTML = "";

    const activeAlerts = [];

    if (systemState.crying) {
        activeAlerts.push({ text: "Alert: Crying Detected", type: "alert-badge" });
    }
    if (!systemState.checkingPresence && !systemState.childDetected) {
        activeAlerts.push({ text: "Alert: Child Not Detected", type: "alert-badge" });
    }
    if (systemState.darknessState === "DARK_ALERT") {
        activeAlerts.push({ text: "Alert: Dark Room Detected", type: "alert-badge" });
    } else if (systemState.darknessState === "WAITING") {
        activeAlerts.push({ text: "Checking Lighting", type: "alert-badge warning-badge" });
    }
    if (systemState.checkingPresence) {
        activeAlerts.push({ text: "Checking Child Presence", type: "alert-badge warning-badge" });
    }

    if (activeAlerts.length === 0) {
        banner.hidden = true;
        return;
    }

    banner.hidden = false;
    activeAlerts.forEach(item => {
        const badge = document.createElement("span");
        badge.className = item.type;
        badge.textContent = item.text;
        banner.appendChild(badge);
    });
}

// Update overall attention status
function updateAttentionStatus() {
    const card = document.getElementById("attention-card");
    const title = document.getElementById("attention-title");
    const message = document.getElementById("attention-message");
    const icon = document.getElementById("attention-icon");

    const hasCriticalAlert =
        systemState.crying ||
        systemState.darknessState === "DARK_ALERT" ||
        (!systemState.checkingPresence && !systemState.childDetected);

    const hasWarning =
        systemState.darknessState === "WAITING" ||
        systemState.checkingPresence;

    if (hasCriticalAlert) {
        card.className = "attention-card alert";
        icon.className = "attention-icon alert";
        title.textContent = "Attention Required";
        message.textContent = "One or more critical conditions require caregiver attention.";
        icon.textContent = "!";
    } else if (hasWarning) {
        card.className = "attention-card warning";
        icon.className = "attention-icon warning";
        title.textContent = "Checking Condition";
        message.textContent = "A temporary condition is being verified before alerting.";
        icon.textContent = "...";
    } else {
        card.className = "attention-card";
        icon.className = "attention-icon";
        title.textContent = "No Attention Needed";
        message.textContent = "All monitored conditions are currently normal.";
        icon.textContent = "✓";
    }

    renderActiveAlertBadges();
}

// Update all monitoring cards
function updateMonitoringPage() {
    updateDarkness();
    updateCrying();
    updateChildPresence();
    updateAttentionStatus();
}

// Add an alert to the history
function addAlert(title, description) {
    const now = new Date();

    alertHistory.unshift({
        time: now.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit"
        }),
        title: title,
        description: description
    });

    // Keep the latest 20 alerts
    alertHistory = alertHistory.slice(0, 20);

    renderAlerts();

    const alertsPage = document.getElementById("alerts-page");
    const alertsPageActive = alertsPage ? alertsPage.classList.contains("active") : false;

    if (!alertsPageActive) {
        unreadAlertsCount += 1;
        updateAlertsBadge();
    }
}

// Display alert history
function renderAlerts() {
    const alertList = document.getElementById("alert-list");
    alertList.innerHTML = "";

    if (alertHistory.length === 0) {
        const emptyMsg = document.createElement("p");
        emptyMsg.className = "empty-message";
        emptyMsg.textContent = "No new alerts yet.";
        alertList.appendChild(emptyMsg);
        return;
    }

    alertHistory.forEach(alert => {
        const item = document.createElement("div");
        item.className = "alert-item";

        const time = document.createElement("div");
        time.className = "alert-time";
        time.textContent = alert.time;

        const content = document.createElement("div");
        content.className = "alert-content";

        const title = document.createElement("strong");
        title.textContent = alert.title;

        const description = document.createElement("span");
        description.textContent = alert.description;

        content.appendChild(title);
        content.appendChild(description);
        item.appendChild(time);
        item.appendChild(content);

        alertList.appendChild(item);
    });
}

// Compare new results with previous results
function checkForChanges() {
    // Store initial state without generating false alerts on first load
    if (previousState === null) {
        previousState = { ...systemState };
        return;
    }

    // Log lighting alert only when entering or leaving DARK_ALERT (ignore WAITING)
    const wasDarkAlert = previousState.darknessState === "DARK_ALERT";
    const isDarkAlert = systemState.darknessState === "DARK_ALERT";

    if (wasDarkAlert !== isDarkAlert) {
        addAlert(
            isDarkAlert ? "Dark alert detected" : "Lighting returned to normal",
            isDarkAlert
                ? "Prolonged low lighting was detected."
                : "Sufficient lighting is detected again."
        );
    }

    if (previousState.crying !== systemState.crying) {
        addAlert(
            systemState.crying ? "Crying detected" : "Crying ended",
            systemState.crying
                ? "A crying sound has been identified."
                : "The sound returned to normal."
        );
    }

    if (
        previousState.childDetected !== systemState.childDetected ||
        previousState.checkingPresence !== systemState.checkingPresence
    ) {
        if (!systemState.checkingPresence) {
            addAlert(
                systemState.childDetected ? "Child detected" : "Child not detected",
                systemState.childDetected
                    ? "The child is visible in the camera view."
                    : "The child has not been detected for the required period."
            );
        }
    }

    previousState = { ...systemState };
}

// Update connection status
function setConnectionStatus(connected) {
    const dot = document.getElementById("connection-dot");
    const text = document.getElementById("connection-text");

    if (connected) {
        dot.className = "status-dot connected";
        text.textContent = "System Connected";
    } else {
        dot.className = "status-dot disconnected";
        text.textContent = "Connection Lost";
    }
}

// Get status data from Flask
async function getSystemStatus() {
    try {
        const response = await fetch("/api/status");

        if (!response.ok) {
            throw new Error("Server response error");
        }

        const data = await response.json();

        systemState.cameraActive = Boolean(data.camera_active);
        systemState.darknessState = String(data.darkness_state || "NORMAL").toUpperCase();
        systemState.darkness = systemState.darknessState === "DARK_ALERT";
        systemState.crying = Boolean(data.crying);
        systemState.childDetected = Boolean(data.child_detected);
        systemState.checkingPresence = Boolean(data.checking_presence);

        checkForChanges();
        updateMonitoringPage();
        setConnectionStatus(true);

        document.getElementById("last-updated").textContent =
            "Last updated: " + new Date().toLocaleTimeString();

    } catch (error) {
        console.error("Unable to retrieve system status:", error);
        setConnectionStatus(false);
    }
    const rawDark = String(data.darkness_state || data.status || "NORMAL")
    .trim()
    .toUpperCase()
    .replace(/\s+/g, "_");

systemState.darknessState = rawDark;
systemState.darkness = rawDark === "DARK_ALERT";
}

// Automatic refresh
function startAutoRefresh() {
    stopAutoRefresh();
    getSystemStatus();
    refreshTimer = setInterval(getSystemStatus, 1000);
}

function stopAutoRefresh() {
    if (refreshTimer !== null) {
        clearInterval(refreshTimer);
        refreshTimer = null;
    }
}

// Settings: automatic refresh
document.getElementById("auto-refresh").addEventListener("change", function () {
    if (this.checked) {
        startAutoRefresh();
    } else {
        stopAutoRefresh();
    }
});

// Manual refresh button
document.getElementById("refresh-button").addEventListener("click", () => {
    getSystemStatus();
});

// Clear alert history
document.getElementById("clear-alerts").addEventListener("click", () => {
    alertHistory = [];
    clearUnreadAlerts();
    renderAlerts();
});

// Load saved email settings from Flask
async function loadEmailSettings() {
    try {
        const response = await fetch("/api/email-settings");
        if (!response.ok) return;
        const data = await response.json();

        const emailInput = document.getElementById("parent-email-input");
        const enabledCheckbox = document.getElementById("email-alerts-enabled");

        if (emailInput) emailInput.value = data.parent_email || "";
        if (enabledCheckbox) enabledCheckbox.checked = Boolean(data.email_enabled);
    } catch (error) {
        console.error("Failed to load email settings:", error);
    }
}

function showEmailFeedback(message, isSuccess) {
    const feedback = document.getElementById("email-feedback");
    if (!feedback) return;
    feedback.textContent = message;
    feedback.className = isSuccess ? "email-feedback success" : "email-feedback error";
}

// Save caregiver email settings
document.getElementById("save-email-btn").addEventListener("click", async () => {
    const parentEmail = document.getElementById("parent-email-input").value.trim();
    const emailEnabled = document.getElementById("email-alerts-enabled").checked;

    if (emailEnabled && !parentEmail) {
        showEmailFeedback("Please enter a valid email address before enabling alerts.", false);
        return;
    }

    try {
        const response = await fetch("/api/email-settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                parent_email: parentEmail,
                email_enabled: emailEnabled
            })
        });

        if (response.ok) {
            showEmailFeedback(
                emailEnabled
                    ? "Caregiver email saved and notifications enabled."
                    : "Settings saved (email notifications are off).",
                true
            );
        } else {
            showEmailFeedback("Could not save email settings.", false);
        }
    } catch (error) {
        showEmailFeedback("Server connection error while saving.", false);
    }
});

// Send test email
document.getElementById("test-email-btn").addEventListener("click", async () => {
    const parentEmail = document.getElementById("parent-email-input").value.trim();

    if (!parentEmail) {
        showEmailFeedback("Enter an email address to send a test alert.", false);
        return;
    }

    showEmailFeedback("Sending test email...", true);

    try {
        const response = await fetch("/api/test-email", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ parent_email: parentEmail })
        });

        const data = await response.json();
        if (response.ok && data.ok) {
            const enabledCheckbox = document.getElementById("email-alerts-enabled");
            if (enabledCheckbox) enabledCheckbox.checked = true;
            showEmailFeedback("Test email sent! Check your inbox.", true);
        } else {
            showEmailFeedback("Failed: " + (data.message || "Check server email settings."), false);
        }
    } catch (error) {
        showEmailFeedback("Server connection error while sending test email.", false);
    }
});

// Start the interface
updateAlertsBadge();
renderAlerts();
updateMonitoringPage();
loadEmailSettings();
startAutoRefresh();