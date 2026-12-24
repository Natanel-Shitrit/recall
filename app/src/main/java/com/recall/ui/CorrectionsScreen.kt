package com.recall.ui

import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.CorrectionRule
import com.recall.app
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Manages the local Common Corrections dictionary (`heard -> written`) that automatically
 * fixes recurring misheard names, acronyms, and Hebrew/English terms across transcripts.
 */
@Composable
fun CorrectionsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val app = context.app
    val rules by app.store.corrections.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()

    CorrectionsScreenContent(
        rules = rules,
        onBack = onBack,
        onAddRule = { heard, written, applyExisting ->
            scope.launch {
                val updated = withContext(Dispatchers.IO) {
                    app.store.upsertCorrection(heard, written)
                    if (applyExisting) app.store.applyCorrectionsToAllRecordings(app.store.corrections.value) else 0
                }
                val msg = if (applyExisting && updated > 0) {
                    "Correction saved & applied to $updated call(s)"
                } else {
                    "Correction saved"
                }
                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            }
        },
        onDeleteRule = { rule ->
            scope.launch(Dispatchers.IO) { app.store.deleteCorrection(rule.id) }
        },
    )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CorrectionsScreenContent(
    rules: List<CorrectionRule>,
    onBack: () -> Unit,
    onAddRule: (heard: String, written: String, applyToExisting: Boolean) -> Unit,
    onDeleteRule: (CorrectionRule) -> Unit,
    modifier: Modifier = Modifier,
) {
    var showAddDialog by remember { mutableStateOf(false) }

    Scaffold(
        modifier = modifier.fillMaxSize(),
        topBar = {
            TopAppBar(
                title = { Text("Common corrections") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(painterResource(R.drawable.ic_back), contentDescription = "Back")
                    }
                },
                actions = {
                    TextButton(onClick = { showAddDialog = true }) {
                        Text("Add")
                    }
                },
            )
        },
    ) { padding ->
        if (rules.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding)
                    .padding(32.dp),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "No corrections yet",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = "Fix recurring misheard names, companies, or Hebrew/English words once — Recall applies them automatically to future transcripts.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    FilledTonalButton(onClick = { showAddDialog = true }) {
                        Text("Add first correction")
                    }
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(padding),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                item(key = "hint") {
                    Text(
                        text = "Applied automatically when new calls are transcribed.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 4.dp, vertical = 2.dp),
                    )
                }
                items(rules, key = { it.heard }) { rule ->
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                Text(
                                    text = rule.heard,
                                    style = MaterialTheme.typography.bodySmall.copy(textDirection = TextDirection.Content),
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                Text(
                                    text = "→ ${rule.written}",
                                    style = MaterialTheme.typography.titleSmall.copy(textDirection = TextDirection.Content),
                                    fontWeight = FontWeight.Medium,
                                )
                            }
                            IconButton(onClick = { onDeleteRule(rule) }) {
                                Icon(
                                    painter = painterResource(R.drawable.ic_delete),
                                    contentDescription = "Delete rule",
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.size(20.dp),
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    if (showAddDialog) {
        var heard by remember { mutableStateOf("") }
        var written by remember { mutableStateOf("") }
        var applyExisting by remember { mutableStateOf(true) }

        AlertDialog(
            onDismissRequest = { showAddDialog = false },
            title = { Text("Add correction") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = heard,
                        onValueChange = { heard = it },
                        label = { Text("Misheard text") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    OutlinedTextField(
                        value = written,
                        onValueChange = { written = it },
                        label = { Text("Replace with") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Checkbox(checked = applyExisting, onCheckedChange = { applyExisting = it })
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Also update existing transcripts",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            },
            confirmButton = {
                TextButton(
                    enabled = heard.trim().isNotEmpty() && written.trim().isNotEmpty(),
                    onClick = {
                        onAddRule(heard.trim(), written.trim(), applyExisting)
                        showAddDialog = false
                    },
                ) {
                    Text("Save")
                }
            },
            dismissButton = {
                TextButton(onClick = { showAddDialog = false }) { Text("Cancel") }
            },
        )
    }
}
