import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_dotenv/flutter_dotenv.dart';
import 'package:http/http.dart' as http;
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:image_picker/image_picker.dart';

class ChatMessage {
  String text;
  final bool isUser;
  final DateTime timestamp;
  final Uint8List? imageBytes;
  Duration? responseDuration;

  ChatMessage({
    required this.text,
    required this.isUser,
    this.imageBytes,
    this.responseDuration,
    DateTime? timestamp,
  }) : timestamp = timestamp ?? DateTime.now();
}

class RagChatScreen extends StatefulWidget {
  const RagChatScreen({super.key});

  @override
  State<RagChatScreen> createState() => _RagChatScreenState();
}

class _RagChatScreenState extends State<RagChatScreen>
    with SingleTickerProviderStateMixin {
  // Design Tokens issus de la maquette HTML/Tailwind
  static const Color kPrimary = Color(0xFF007A3D);
  static const Color kPrimaryContainer = Color(0xFFECFDF5);
  static const Color kOnPrimaryContainer = Color(0xFF064E3B);
  static const Color kSecondary = Color(0xFF0F172A);
  static const Color kSurface = Color(0xFFF8FAFC);
  static const Color kSurfaceCard = Color(0xFFFFFFFF);
  static const Color kSurfaceMuted = Color(0xFFF1F5F9);
  static const Color kOnSurfaceMuted = Color(0xFF475569);
  static const Color kOutline = Color(0xFFE2E8F0);
  static const Color kError = Color(0xFFDC2626);

  // Historique conservé en mémoire entre les navigations
  static final List<ChatMessage> _savedHistory = [];

  final TextEditingController _controller = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  final ImagePicker _picker = ImagePicker();

  bool _isLoading = false;
  Uint8List? _selectedImageBytes;
  http.Client? _activeClient;
  StreamSubscription<String>? _streamSub;
  Stopwatch? _activeStopwatch;

  late final AnimationController _pulseController;
  late final String baseUrl = dotenv.env['RAG_API_URL']!;

  @override
  void initState() {
    super.initState();
    _pulseController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1100),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _streamSub?.cancel();
    _activeClient?.close();
    _pulseController.dispose();
    _controller.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  String _formatTime(DateTime dt) {
    final hours = dt.hour.toString().padLeft(2, '0');
    final minutes = dt.minute.toString().padLeft(2, '0');
    return '$hours:$minutes';
  }

  String _formatDuration(Duration d) {
    if (d.inSeconds < 60) {
      return '${(d.inMilliseconds / 1000).toStringAsFixed(1)}s';
    }
    final mins = d.inMinutes;
    final secs = d.inSeconds % 60;
    return '${mins}m ${secs}s';
  }

  void _showToast(String message, {IconData icon = Icons.info_outline}) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          behavior: SnackBarBehavior.floating,
          backgroundColor: kSecondary,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
            side: const BorderSide(color: Color(0xFF334155)),
          ),
          margin: const EdgeInsets.fromLTRB(16, 0, 16, 92),
          duration: const Duration(seconds: 2),
          content: Row(
            children: [
              Icon(icon, color: kPrimary, size: 18),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  message,
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        ),
      );
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          0.0,
          duration: const Duration(milliseconds: 80),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _copyToClipboard(String text) {
    final clean = _stripImageMarkdown(text).trim();
    if (clean.isEmpty) return;
    Clipboard.setData(ClipboardData(text: clean));
    _showToast('Réponse copiée dans le presse-papiers', icon: Icons.check_circle);
  }

  void _startNewChat() {
    if (_isLoading) return;
    setState(() {
      _savedHistory.clear();
      _selectedImageBytes = null;
      _controller.clear();
    });
    _showToast('Nouvelle discussion démarrée');
  }

  Future<void> _confirmClearHistory() async {
    if (_isLoading || _savedHistory.isEmpty) return;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: kSurfaceCard,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        title: const Text(
          'Supprimer l\'historique ?',
          style: TextStyle(color: kSecondary, fontWeight: FontWeight.w700),
        ),
        content: const Text(
          'Tous les messages de cette conversation seront définitivement effacés.',
          style: TextStyle(color: kOnSurfaceMuted, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Annuler', style: TextStyle(color: kOnSurfaceMuted)),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            style: TextButton.styleFrom(foregroundColor: kError),
            child: const Text('Supprimer', style: TextStyle(fontWeight: FontWeight.w600)),
          ),
        ],
      ),
    );

    if (confirmed == true && mounted) {
      setState(() {
        _savedHistory.clear();
        _selectedImageBytes = null;
      });
    }
  }

  void _showIndexedBrochuresSheet() {
    showModalBottomSheet(
      context: context,
      backgroundColor: kSurfaceCard,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (ctx) => Padding(
        padding: const EdgeInsets.fromLTRB(20, 14, 20, 28),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Center(
              child: Container(
                width: 40,
                height: 4,
                margin: const EdgeInsets.only(bottom: 16),
                decoration: BoxDecoration(
                  color: const Color(0xFFCBD5E1),
                  borderRadius: BorderRadius.circular(99),
                ),
              ),
            ),
            Row(
              children: [
                const Icon(Icons.library_books_outlined, color: kPrimary, size: 22),
                const SizedBox(width: 8),
                const Expanded(
                  child: Text(
                    'Index Documentaire EMSI',
                    style: TextStyle(
                      fontSize: 16,
                      fontWeight: FontWeight.w700,
                      color: kSecondary,
                    ),
                  ),
                ),
                IconButton(
                  onPressed: () => Navigator.pop(ctx),
                  icon: const Icon(Icons.close, size: 20, color: kOnSurfaceMuted),
                ),
              ],
            ),
            const Text(
              'Base vectorielle Qdrant (bge-m3 + CLIP) indexée pour l\'année en cours :',
              style: TextStyle(fontSize: 12, color: kOnSurfaceMuted),
            ),
            const SizedBox(height: 14),
            _buildBrochureTile(
              icon: Icons.picture_as_pdf_outlined,
              title: 'Brochure Officielle EMSI',
              subtitle: 'Filières d\'ingénieur, 19 campus, admissions & gouvernance',
            ),
            const SizedBox(height: 10),
            _buildBrochureTile(
              icon: Icons.picture_as_pdf_outlined,
              title: 'Option IIR (Ingénierie Informatique & Réseaux)',
              subtitle: 'Programme S8-S10, modules Cloud, IA, Cybersécurité & débouchés',
            ),
            const SizedBox(height: 10),
            _buildBrochureTile(
              icon: Icons.apartment_outlined,
              title: 'Guide des 19 Campus Maroc',
              subtitle: 'Casablanca, Rabat, Marrakech, Tanger, Fès',
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildBrochureTile({
    required IconData icon,
    required String title,
    required String subtitle,
  }) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: kSurfaceMuted,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: kOutline),
      ),
      child: Row(
        children: [
          Icon(icon, color: kPrimary, size: 22),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: kSecondary,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  subtitle,
                  style: const TextStyle(fontSize: 11, color: kOnSurfaceMuted),
                ),
              ],
            ),
          ),
          Container(
            width: 8,
            height: 8,
            decoration: const BoxDecoration(color: kPrimary, shape: BoxShape.circle),
          ),
        ],
      ),
    );
  }

  Future<void> _pickImage() async {
    if (_isLoading) return;
    try {
      final XFile? picked = await _picker.pickImage(
        source: ImageSource.gallery,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 80,
      );
      if (picked != null) {
        final bytes = await picked.readAsBytes();
        if (!mounted) return;
        setState(() {
          _selectedImageBytes = bytes;
        });
        _showToast('Photo jointe : ${picked.name}', icon: Icons.photo_camera_outlined);
      }
    } catch (e) {
      _showToast('Erreur sélection image : $e', icon: Icons.error_outline);
    }
  }

  void _stopGeneration() {
    _streamSub?.cancel();
    _activeClient?.close();
    _activeStopwatch?.stop();
    if (!mounted) return;
    setState(() {
      if (_savedHistory.isNotEmpty && !_savedHistory.first.isUser) {
        if (_savedHistory.first.text.trim().isEmpty) {
          _savedHistory.first.text = 'Génération interrompue.';
        }
        _savedHistory.first.responseDuration = _activeStopwatch?.elapsed;
      }
      _isLoading = false;
    });
    _showToast('Génération suspendue');
  }

  Future<void> _sendMessage([String? presetQuestion]) async {
    if (presetQuestion != null) {
      _controller.text = presetQuestion;
    }
    final text = _controller.text.trim();
    final imageToSend = _selectedImageBytes;

    if ((text.isEmpty && imageToSend == null) || _isLoading) return;

    final now = DateTime.now();
    final stopwatch = Stopwatch()..start();
    _activeStopwatch = stopwatch;

    setState(() {
      _savedHistory.insert(
        0,
        ChatMessage(
          text: text,
          isUser: true,
          imageBytes: imageToSend,
          timestamp: now,
        ),
      );
      _savedHistory.insert(
        0,
        ChatMessage(text: '', isUser: false, timestamp: now),
      );
      _isLoading = true;
      _selectedImageBytes = null;
    });

    _controller.clear();
    _scrollToBottom();

    final client = http.Client();
    _activeClient = client;

    try {
      final request = http.Request('POST', Uri.parse('$baseUrl/ask'));
      request.headers['Content-Type'] = 'application/json';
      request.headers['Accept'] = 'text/plain';

      final Map<String, dynamic> payload = {
        'question': text,
        if (imageToSend != null) 'image_base64': base64Encode(imageToSend),
      };
      request.body = jsonEncode(payload);

      final response = await client.send(request);

      if (response.statusCode == 200) {
        _streamSub = response.stream
            .transform(const Utf8Decoder(allowMalformed: true))
            .listen(
          (String chunk) {
            if (!mounted) return;
            if (chunk.isNotEmpty) {
              setState(() {
                _savedHistory.first.text += chunk;
              });
              _scrollToBottom();
            }
          },
          onDone: () {
            stopwatch.stop();
            if (!mounted) return;
            setState(() {
              _savedHistory.first.responseDuration = stopwatch.elapsed;
              _isLoading = false;
            });
            client.close();
          },
          onError: (error) {
            stopwatch.stop();
            if (!mounted) return;
            setState(() {
              _savedHistory.first.text +=
                  '\n[Erreur de connexion lors du streaming]';
              _savedHistory.first.responseDuration = stopwatch.elapsed;
              _isLoading = false;
            });
            client.close();
          },
        );
      } else {
        stopwatch.stop();
        if (!mounted) return;
        setState(() {
          _savedHistory.first.text = 'Erreur serveur (${response.statusCode})';
          _savedHistory.first.responseDuration = stopwatch.elapsed;
          _isLoading = false;
        });
        client.close();
      }
    } catch (e) {
      stopwatch.stop();
      if (!mounted) return;
      setState(() {
        _savedHistory.first.text = 'Impossible de joindre le serveur FastAPI.';
        _savedHistory.first.responseDuration = stopwatch.elapsed;
        _isLoading = false;
      });
      client.close();
    }
  }

  // Extrait l'URL de l'image markdown ![Image](http://...) générée par le backend
  String? _extractImageUrl(String markdownText) {
    final match = RegExp(r'!\[[^\]]*\]\(([^)]+)\)').firstMatch(markdownText);
    return match?.group(1)?.trim();
  }

  // Retire le tag ![Image](...) du texte principal pour l'afficher dans sa propre carte zoomable
  String _stripImageMarkdown(String markdownText) {
    return markdownText
        .replaceAll(RegExp(r'\n*!\[[^\]]*\]\(([^)]+)\)\n*'), '\n')
        .trim();
  }

  // Détecte les citations de brochures (ex: Brochure-EMSI.pdf p.5) pour afficher les pilules sources
  List<String> _extractCitations(String text) {
    final matches = RegExp(
      r'([A-Za-z0-9_-]+\.pdf(?:\s*p\.\s*\d+(?:[,\-]\d+)*)?)',
      caseSensitive: false,
    ).allMatches(text);
    final seen = <String>{};
    for (final m in matches) {
      final label = m.group(1)?.trim();
      if (label != null && label.isNotEmpty) {
        seen.add(label);
      }
    }
    return seen.toList();
  }

  void _openLightbox(String imageUrl, {String caption = 'Extrait documentaire EMSI'}) {
    showDialog(
      context: context,
      barrierColor: kSecondary.withValues(alpha: 0.9),
      builder: (ctx) => Dialog(
        backgroundColor: kSecondary,
        insetPadding: const EdgeInsets.all(14),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: Color(0xFF334155)),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            // Header Lightbox
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 10, 12),
              child: Row(
                children: [
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Aperçu Documentaire RAG',
                          style: TextStyle(
                            color: Colors.white,
                            fontSize: 15,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        SizedBox(height: 2),
                        Text(
                          'Pincez ou double-cliquez pour zoomer',
                          style: TextStyle(color: Color(0xFF94A3B8), fontSize: 11),
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    onPressed: () => Navigator.pop(ctx),
                    style: IconButton.styleFrom(
                      backgroundColor: const Color(0xFF1E293B),
                      foregroundColor: Colors.white,
                    ),
                    icon: const Icon(Icons.close, size: 18),
                  ),
                ],
              ),
            ),
            const Divider(height: 1, color: Color(0xFF1E293B)),
            // Zone Zoomable
            Container(
              color: Colors.black,
              constraints: BoxConstraints(
                maxHeight: MediaQuery.of(context).size.height * 0.58,
              ),
              child: InteractiveViewer(
                minScale: 0.8,
                maxScale: 4.0,
                child: Image.network(
                  imageUrl,
                  fit: BoxFit.contain,
                  errorBuilder: (_, __, ___) => const Padding(
                    padding: EdgeInsets.all(32),
                    child: Text(
                      'Impossible de charger l\'image.',
                      style: TextStyle(color: Colors.white70),
                    ),
                  ),
                ),
              ),
            ),
            // Footer Lightbox
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              child: Row(
                children: [
                  const Icon(Icons.verified_outlined, color: kPrimary, size: 18),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      caption,
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: kSurface,
      appBar: _buildTopAppBar(),
      body: Column(
        children: [
          Expanded(
            child: _savedHistory.isEmpty
                ? _buildWelcomeHero()
                : ListView.builder(
                    controller: _scrollController,
                    reverse: true,
                    padding: const EdgeInsets.fromLTRB(16, 16, 16, 20),
                    itemCount: _savedHistory.length,
                    itemBuilder: (context, index) {
                      final msg = _savedHistory[index];
                      final isStreamingCurrent =
                          !msg.isUser && index == 0 && _isLoading;

                      return Padding(
                        padding: const EdgeInsets.only(bottom: 16),
                        child: msg.isUser
                            ? _buildUserBubble(msg)
                            : _buildAssistantCard(msg, isStreamingCurrent),
                      );
                    },
                  ),
          ),
          _buildBottomInputDock(),
        ],
      ),
    );
  }

  PreferredSizeWidget _buildTopAppBar() {
    return AppBar(
      backgroundColor: kSurfaceCard,
      surfaceTintColor: Colors.transparent,
      elevation: 0,
      titleSpacing: 16,
      bottom: PreferredSize(
        preferredSize: const Size.fromHeight(1),
        child: Container(height: 1, color: kOutline),
      ),
      title: Row(
        children: [
          // Badge blason EMSI + indicateur vert en ligne
          Stack(
            clipBehavior: Clip.none,
            children: [
              Container(
                width: 40,
                height: 40,
                decoration: BoxDecoration(
                  color: kPrimaryContainer,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: kPrimary.withValues(alpha: 0.25)),
                ),
                child: const Icon(Icons.school, color: kPrimary, size: 22),
              ),
              Positioned(
                bottom: -2,
                right: -2,
                child: Container(
                  width: 12,
                  height: 12,
                  decoration: BoxDecoration(
                    color: kPrimary,
                    shape: BoxShape.circle,
                    border: Border.all(color: kSurfaceCard, width: 2),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Flexible(
                      child: Text(
                        'EMSI Assistant',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                          color: kSecondary,
                          letterSpacing: -0.1,
                        ),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    const SizedBox(width: 6),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                      decoration: BoxDecoration(
                        color: kPrimaryContainer,
                        borderRadius: BorderRadius.circular(4),
                        border: Border.all(color: kPrimary.withValues(alpha: 0.25)),
                      ),
                      child: const Text(
                        'RAG IA',
                        style: TextStyle(
                          fontSize: 10,
                          fontWeight: FontWeight.w700,
                          color: kOnPrimaryContainer,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 1),
                const Text(
                  'Brochures & Filières • IA Multimodale',
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w500,
                    color: kOnSurfaceMuted,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ],
            ),
          ),
        ],
      ),
      actions: [
        IconButton(
          icon: const Icon(Icons.menu_book_outlined, size: 21, color: kOnSurfaceMuted),
          tooltip: 'Brochures indexées',
          onPressed: _showIndexedBrochuresSheet,
        ),
        IconButton(
          icon: const Icon(Icons.edit_square, size: 20, color: kOnSurfaceMuted),
          tooltip: 'Nouvelle conversation',
          onPressed: _isLoading ? null : _startNewChat,
        ),
        if (_savedHistory.isNotEmpty)
          IconButton(
            icon: const Icon(Icons.delete_outline, size: 20, color: kOnSurfaceMuted),
            tooltip: 'Supprimer l\'historique',
            onPressed: _isLoading ? null : _confirmClearHistory,
          ),
        const SizedBox(width: 4),
      ],
    );
  }

  Widget _buildWelcomeHero() {
    final suggestions = [
      (Icons.school_outlined, 'Quelles sont les 6 filières d\'ingénieur ?'),
      (Icons.badge_outlined, 'Qui est le Directeur Général de l\'EMSI ?'),
      (Icons.hub_outlined, 'Programme et débouchés de l\'option IIR'),
      (Icons.domain_outlined, 'Quels sont les campus de l\'EMSI au Maroc ?'),
    ];

    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(16, 20, 16, 24),
      child: Container(
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: kSurfaceCard,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: kOutline),
          boxShadow: [
            BoxShadow(
              color: kSecondary.withValues(alpha: 0.03),
              blurRadius: 10,
              offset: const Offset(0, 2),
            ),
          ],
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  width: 42,
                  height: 42,
                  decoration: BoxDecoration(
                    color: kPrimaryContainer,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: const Icon(Icons.auto_awesome, color: kPrimary, size: 22),
                ),
                const SizedBox(width: 12),
                const Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Bienvenue sur EMSI Assistant',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                          color: kSecondary,
                        ),
                      ),
                      SizedBox(height: 4),
                      Text(
                        'Interrogez l\'intelligence multimodale sur les filières d\'ingénieur, programmes académiques, direction ou joignez une photo/schéma.',
                        style: TextStyle(
                          fontSize: 12.5,
                          height: 1.4,
                          color: kOnSurfaceMuted,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 16),
              child: Divider(height: 1, color: kOutline),
            ),
            const Row(
              children: [
                Icon(Icons.tips_and_updates_outlined, size: 15, color: kPrimary),
                SizedBox(width: 6),
                Text(
                  'SUGGESTIONS RAPIDES',
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.5,
                    color: kSecondary,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            ...suggestions.map(
              (item) => Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: InkWell(
                  onTap: () => _sendMessage(item.$2),
                  borderRadius: BorderRadius.circular(12),
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 11),
                    decoration: BoxDecoration(
                      color: kSurfaceMuted,
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(color: kOutline),
                    ),
                    child: Row(
                      children: [
                        Icon(item.$1, size: 18, color: kPrimary),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            item.$2,
                            style: const TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w600,
                              color: kSecondary,
                            ),
                          ),
                        ),
                        const Icon(
                          Icons.arrow_forward,
                          size: 16,
                          color: kOnSurfaceMuted,
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildUserBubble(ChatMessage msg) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.end,
      children: [
        Container(
          constraints: BoxConstraints(
            maxWidth: MediaQuery.of(context).size.width * 0.84,
          ),
          padding: const EdgeInsets.all(14),
          decoration: const BoxDecoration(
            color: kPrimary,
            borderRadius: BorderRadius.only(
              topLeft: Radius.circular(18),
              topRight: Radius.circular(4),
              bottomLeft: Radius.circular(18),
              bottomRight: Radius.circular(18),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              if (msg.imageBytes != null) ...[
                Stack(
                  children: [
                    ClipRRect(
                      borderRadius: BorderRadius.circular(12),
                      child: Image.memory(
                        msg.imageBytes!,
                        height: 145,
                        width: double.infinity,
                        fit: BoxFit.cover,
                      ),
                    ),
                    Positioned(
                      bottom: 8,
                      left: 8,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                        decoration: BoxDecoration(
                          color: kSecondary.withValues(alpha: 0.8),
                          borderRadius: BorderRadius.circular(6),
                        ),
                        child: const Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(Icons.photo_camera, size: 12, color: Colors.white),
                            SizedBox(width: 4),
                            Text(
                              'Image jointe',
                              style: TextStyle(color: Colors.white, fontSize: 10),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
                if (msg.text.isNotEmpty) const SizedBox(height: 10),
              ],
              if (msg.text.isNotEmpty)
                Text(
                  msg.text,
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 14,
                    height: 1.4,
                  ),
                ),
            ],
          ),
        ),
        const SizedBox(height: 4),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              _formatTime(msg.timestamp),
              style: const TextStyle(
                fontSize: 11,
                fontWeight: FontWeight.w500,
                color: kOnSurfaceMuted,
              ),
            ),
            const SizedBox(width: 4),
            const Icon(Icons.done_all, size: 14, color: kPrimary),
          ],
        ),
      ],
    );
  }

  Widget _buildAssistantCard(ChatMessage msg, bool isStreamingCurrent) {
    final extractedImageUrl =
        isStreamingCurrent ? null : _extractImageUrl(msg.text);
    final displayText =
        isStreamingCurrent ? msg.text : _stripImageMarkdown(msg.text);
    final citations =
        isStreamingCurrent ? const <String>[] : _extractCitations(displayText);

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Avatar IA EMSI
        Container(
          width: 32,
          height: 32,
          margin: const EdgeInsets.only(top: 2),
          decoration: BoxDecoration(
            color: kPrimary,
            borderRadius: BorderRadius.circular(10),
          ),
          child: const Icon(Icons.school, color: Colors.white, size: 17),
        ),
        const SizedBox(width: 10),
        // Carte blanche élevée
        Expanded(
          child: Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: kSurfaceCard,
              borderRadius: BorderRadius.circular(18),
              border: Border.all(color: kOutline),
              boxShadow: [
                BoxShadow(
                  color: kSecondary.withValues(alpha: 0.03),
                  blurRadius: 8,
                  offset: const Offset(0, 2),
                ),
              ],
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // En-tête de la carte : Statut Streaming ou Badge RAG Vérifié + Copier
                Row(
                  children: [
                    if (isStreamingCurrent) ...[
                      FadeTransition(
                        opacity: _pulseController,
                        child: Container(
                          width: 8,
                          height: 8,
                          decoration: const BoxDecoration(
                            color: kPrimary,
                            shape: BoxShape.circle,
                          ),
                        ),
                      ),
                      const SizedBox(width: 6),
                      const Expanded(
                        child: Text(
                          'Génération en direct (SSE Stream)...',
                          style: TextStyle(
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                            color: kPrimary,
                          ),
                        ),
                      ),
                    ] else ...[
                      const Text(
                        'EMSI Assistant',
                        style: TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w700,
                          color: kSecondary,
                        ),
                      ),
                      const SizedBox(width: 6),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 2,
                        ),
                        decoration: BoxDecoration(
                          color: kPrimaryContainer,
                          borderRadius: BorderRadius.circular(99),
                          border: Border.all(color: kPrimary.withValues(alpha: 0.2)),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Container(
                              width: 5,
                              height: 5,
                              decoration: const BoxDecoration(
                                color: kPrimary,
                                shape: BoxShape.circle,
                              ),
                            ),
                            const SizedBox(width: 4),
                            const Text(
                              'RAG Vérifié',
                              style: TextStyle(
                                fontSize: 10.5,
                                fontWeight: FontWeight.w600,
                                color: kOnPrimaryContainer,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const Spacer(),
                      if (displayText.isNotEmpty)
                        InkWell(
                          onTap: () => _copyToClipboard(displayText),
                          borderRadius: BorderRadius.circular(6),
                          child: const Padding(
                            padding: EdgeInsets.all(4),
                            child: Icon(
                              Icons.content_copy,
                              size: 15,
                              color: kOnSurfaceMuted,
                            ),
                          ),
                        ),
                    ],
                  ],
                ),
                const Padding(
                  padding: EdgeInsets.symmetric(vertical: 10),
                  child: Divider(height: 1, color: kOutline),
                ),

                // Corps du message (Streaming brut ou Markdown structuré)
                if (isStreamingCurrent)
                  Text(
                    displayText.isEmpty
                        ? 'Recherche vectorielle dans les brochures EMSI... ▋'
                        : '$displayText ▋',
                    style: const TextStyle(
                      color: kSecondary,
                      fontSize: 14,
                      height: 1.45,
                    ),
                  )
                else
                  MarkdownBody(
                    data: displayText,
                    selectable: true,
                    styleSheet: MarkdownStyleSheet(
                      p: const TextStyle(
                        color: kSecondary,
                        fontSize: 14,
                        height: 1.45,
                      ),
                      strong: const TextStyle(
                        color: kSecondary,
                        fontWeight: FontWeight.w700,
                      ),
                      listBullet: const TextStyle(
                        color: kPrimary,
                        fontWeight: FontWeight.bold,
                      ),
                      h1: const TextStyle(
                        color: kSecondary,
                        fontSize: 17,
                        fontWeight: FontWeight.w700,
                      ),
                      h2: const TextStyle(
                        color: kSecondary,
                        fontSize: 15.5,
                        fontWeight: FontWeight.w700,
                      ),
                      h3: const TextStyle(
                        color: kSecondary,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),

                // Carte Aperçu Image / Schéma Associé avec déclencheur Lightbox
                if (extractedImageUrl != null && extractedImageUrl.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  const Row(
                    children: [
                      Icon(Icons.schema_outlined, size: 15, color: kPrimary),
                      SizedBox(width: 6),
                      Text(
                        'Document / Visuel Associé :',
                        style: TextStyle(
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                          color: kSecondary,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  InkWell(
                    onTap: () => _openLightbox(
                      extractedImageUrl,
                      caption: citations.isNotEmpty
                          ? citations.first
                          : 'Extrait Brochure EMSI',
                    ),
                    borderRadius: BorderRadius.circular(12),
                    child: Container(
                      decoration: BoxDecoration(
                        color: kSurfaceMuted,
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(color: kOutline),
                      ),
                      clipBehavior: Clip.antiAlias,
                      child: Column(
                        children: [
                          Image.network(
                            extractedImageUrl,
                            height: 170,
                            width: double.infinity,
                            fit: BoxFit.cover,
                            errorBuilder: (_, __, ___) => const Padding(
                              padding: EdgeInsets.all(16),
                              child: Text(
                                'Aperçu indisponible',
                                style: TextStyle(
                                  fontSize: 12,
                                  color: kOnSurfaceMuted,
                                ),
                              ),
                            ),
                          ),
                          Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 10,
                              vertical: 8,
                            ),
                            color: kSurfaceCard,
                            child: const Row(
                              children: [
                                Icon(Icons.fullscreen, size: 16, color: kPrimary),
                                SizedBox(width: 6),
                                Expanded(
                                  child: Text(
                                    'Agrandir l\'aperçu haute résolution',
                                    style: TextStyle(
                                      fontSize: 11.5,
                                      fontWeight: FontWeight.w600,
                                      color: kSecondary,
                                    ),
                                  ),
                                ),
                                Icon(
                                  Icons.open_in_full,
                                  size: 14,
                                  color: kOnSurfaceMuted,
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],

                // Footer : Pilules de sources détectées + Horodatage / Temps de génération
                if (!isStreamingCurrent) ...[
                  const Padding(
                    padding: EdgeInsets.only(top: 12, bottom: 8),
                    child: Divider(height: 1, color: kOutline),
                  ),
                  if (citations.isNotEmpty) ...[
                    Wrap(
                      spacing: 6,
                      runSpacing: 6,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        const Text(
                          'SOURCES :',
                          style: TextStyle(
                            fontSize: 10,
                            fontWeight: FontWeight.w700,
                            letterSpacing: 0.4,
                            color: kOnSurfaceMuted,
                          ),
                        ),
                        ...citations.map(
                          (src) => Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 9,
                              vertical: 4,
                            ),
                            decoration: BoxDecoration(
                              color: kPrimaryContainer,
                              borderRadius: BorderRadius.circular(99),
                              border: Border.all(
                                color: kPrimary.withValues(alpha: 0.25),
                              ),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                const Icon(
                                  Icons.verified,
                                  size: 12,
                                  color: kPrimary,
                                ),
                                const SizedBox(width: 4),
                                Text(
                                  src,
                                  style: const TextStyle(
                                    fontSize: 11,
                                    fontWeight: FontWeight.w600,
                                    color: kOnPrimaryContainer,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                  ],
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Text(
                        msg.responseDuration != null
                            ? '${_formatTime(msg.timestamp)} • ${_formatDuration(msg.responseDuration!)}'
                            : _formatTime(msg.timestamp),
                        style: const TextStyle(
                          fontSize: 11,
                          color: kOnSurfaceMuted,
                        ),
                      ),
                      const Text(
                        'EMSI RAG v2.4',
                        style: TextStyle(
                          fontSize: 10.5,
                          fontWeight: FontWeight.w500,
                          color: kOnSurfaceMuted,
                        ),
                      ),
                    ],
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildBottomInputDock() {
    return Container(
      padding: EdgeInsets.fromLTRB(
        14,
        10,
        14,
        10 + MediaQuery.of(context).padding.bottom,
      ),
      decoration: const BoxDecoration(
        color: kSurface,
        border: Border(top: BorderSide(color: kOutline)),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          // Miniature de l'image sélectionnée avant envoi
          if (_selectedImageBytes != null)
            Container(
              margin: const EdgeInsets.only(bottom: 8),
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: kSurfaceCard,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: kOutline),
              ),
              child: Row(
                children: [
                  ClipRRect(
                    borderRadius: BorderRadius.circular(8),
                    child: Image.memory(
                      _selectedImageBytes!,
                      height: 52,
                      width: 52,
                      fit: BoxFit.cover,
                    ),
                  ),
                  const SizedBox(width: 10),
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Image prête pour analyse CLIP',
                          style: TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w600,
                            color: kSecondary,
                          ),
                        ),
                        Text(
                          'Ajoutez une question ou envoyez directement',
                          style: TextStyle(fontSize: 11, color: kOnSurfaceMuted),
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    onPressed: () => setState(() => _selectedImageBytes = null),
                    icon: const Icon(Icons.close, size: 18, color: kOnSurfaceMuted),
                  ),
                ],
              ),
            ),

          // Conteneur flottant d'entrée multimodale
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
            decoration: BoxDecoration(
              color: kSurfaceCard,
              borderRadius: BorderRadius.circular(18),
              border: Border.all(color: kOutline),
              boxShadow: [
                BoxShadow(
                  color: kSecondary.withValues(alpha: 0.06),
                  blurRadius: 14,
                  offset: const Offset(0, 4),
                ),
              ],
            ),
            child: Row(
              children: [
                IconButton(
                  onPressed: _isLoading ? null : _pickImage,
                  style: IconButton.styleFrom(
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                  icon: const Icon(
                    Icons.add_a_photo_outlined,
                    color: kOnSurfaceMuted,
                    size: 21,
                  ),
                  tooltip: 'Joindre une photo ou un schéma',
                ),
                Expanded(
                  child: TextField(
                    controller: _controller,
                    style: const TextStyle(fontSize: 14, color: kSecondary),
                    decoration: const InputDecoration(
                      hintText: 'Posez une question ou envoyez une photo...',
                      hintStyle: TextStyle(color: kOnSurfaceMuted, fontSize: 13.5),
                      border: InputBorder.none,
                      contentPadding: EdgeInsets.symmetric(horizontal: 8, vertical: 10),
                    ),
                    onSubmitted: (_) => _isLoading ? null : _sendMessage(),
                  ),
                ),
                const SizedBox(width: 4),
                // Bouton Envoyer / Stop génération
                SizedBox(
                  width: 40,
                  height: 40,
                  child: ElevatedButton(
                    onPressed: _isLoading ? _stopGeneration : () => _sendMessage(),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: _isLoading ? kSecondary : kPrimary,
                      foregroundColor: Colors.white,
                      padding: EdgeInsets.zero,
                      elevation: 0,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Icon(
                      _isLoading ? Icons.stop_rounded : Icons.arrow_upward_rounded,
                      size: 20,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 6),
          const Padding(
            padding: EdgeInsets.symmetric(horizontal: 6),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Row(
                  children: [
                    Icon(Icons.verified_user_outlined, size: 13, color: kPrimary),
                    SizedBox(width: 4),
                    Text(
                      'RAG IA • Données académiques certifiées',
                      style: TextStyle(fontSize: 10.5, color: kOnSurfaceMuted),
                    ),
                  ],
                ),
                Text(
                  '19 Campus',
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w600,
                    color: kOnSurfaceMuted,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}