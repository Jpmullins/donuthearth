package hearth.minecraft;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonPrimitive;
import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerChunkEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerEntityEvents;
import net.fabricmc.fabric.api.event.player.UseBlockCallback;
import net.fabricmc.fabric.api.event.player.UseEntityCallback;
import net.fabricmc.fabric.api.event.player.PlayerBlockBreakEvents;
import net.fabricmc.fabric.api.message.v1.ServerMessageEvents;
import net.fabricmc.fabric.api.networking.v1.PayloadTypeRegistry;
import net.fabricmc.fabric.api.networking.v1.ServerPlayNetworking;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.block.entity.BarrelBlockEntity;
import net.minecraft.block.entity.LecternBlockEntity;
import net.minecraft.block.entity.SignBlockEntity;
import net.minecraft.command.argument.EntityAnchorArgumentType;
import net.minecraft.component.DataComponentTypes;
import net.minecraft.component.type.FoodComponent;
import net.minecraft.entity.passive.VillagerEntity;
import net.minecraft.entity.EquipmentSlot;
import net.minecraft.entity.ItemEntity;
import net.minecraft.entity.LivingEntity;
import net.minecraft.entity.attribute.EntityAttributes;
import net.minecraft.entity.attribute.EntityAttributeModifier;
import net.minecraft.entity.damage.DamageTypes;
import net.minecraft.entity.decoration.DisplayEntity;
import net.minecraft.entity.vehicle.BoatEntity;
import net.minecraft.inventory.Inventory;
import net.minecraft.item.Item;
import net.minecraft.item.ItemStack;
import net.minecraft.registry.Registries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.ActionResult;
import net.minecraft.util.Arm;
import net.minecraft.util.Hand;
import net.minecraft.util.Identifier;
import net.minecraft.util.hit.HitResult;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Box;
import net.minecraft.util.math.ChunkPos;
import net.minecraft.util.math.Direction;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.World;
import net.minecraft.world.LightType;
import net.minecraft.world.RaycastContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayDeque;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

public final class HearthMod implements ModInitializer {
    static final Gson JSON = new Gson();
    private static final Logger LOGGER = LoggerFactory.getLogger("Hearth");
    private static final long DAY = 1920;
    private static final String[] PHASES = {"Morning", "Midday", "Afternoon", "Evening"};
    private static final String[] SEASONS = {"Spring", "Summer", "Autumn", "Winter"};
    private static final Identifier EMPTY_RESERVE = Identifier.of("hearth", "empty_reserve");
    private static final String FIXED_DISPLAY = "hearth_comparison";
    private static final String COUNTER_SLOT = "hearth_market_slot";
    private static final String SERVING_SLOT = "hearth_serving_slot";
    private static final String LABEL_PREFIX = "Tray label: ";
    private static final String SERVINGS_PREFIX = "Servings at ";
    private static final double REFERENCE_REACH_SQUARED = 20.25;
    private static final double MIN_SHOW_DISTANCE_SQUARED = 1.69;
    private static final double CLOSE_SHOW_DISTANCE_SQUARED = 3.24;
    private static final int PROP_PRESENTATION_TICKS = 220;
    private static final int CLOSE_SHOW_TICKS = 70;
    public static final String WINDFALL = "hearth_windfall";
    private static final String MARKET_COUNTER = "Market counter";
    private static final String MARKET_CHECK = "Market tally and counter";
    private static final String MARKET_TALLY = "Market tally";
    private static final String ALL_ITEMS = "All items";
    private static HearthMod active;

    private final Map<String, Place> places = new LinkedHashMap<>();
    private final Map<String, PropMaterial> propMaterials = new HashMap<>();
    private final Set<String> migratedProps = new HashSet<>();
    private final Set<BlockPos> cupboardMaterialsPending = new HashSet<>();
    private final Map<String, Goal> goals = new HashMap<>();
    private final Map<String, Physiology> bodies = new HashMap<>();
    private final Map<String, Dialogue> dialogues = new HashMap<>();
    private final Map<String, Long> speakingUntil = new HashMap<>();
    private final ArrayDeque<Event> events = new ArrayDeque<>();
    private final ArrayDeque<VillagerEntity> legacyResidents = new ArrayDeque<>();
    private Path home;
    private JsonObject atlas;
    private String learner = "Ember";
    private long lastBodyTick = -1;
    private long calendarSlot = -1;
    private Vec3d maraLastSawEmber;
    private Vec3d maraLastSawHeading = Vec3d.ZERO;
    private long maraLastSightTick = -1;
    private Vec3d maraSearchTarget;
    private int maraSearchStep;
    private long maraSearchingUntil;
    private long vocalReadyTick;
    private long lastVocalSequence = -1;
    private VocalAssembly vocalDrive;
    private long lastReachTick = -60;
    private long maraLastFedEmber = -1;
    private long maraLastSawEmberEat = -1;
    private long maraLastDeclinedFood = -1;
    private long lastEncouragedResponse = -1;
    private long maraWelcomesUntil = -1;
    private SharedAttention sharedAttention;
    private HeldAttention heldAttention;
    private ServingLook servingLook;
    private final Map<String, PropOffer> propOffers = new HashMap<>();
    private ComparisonChoice comparisonChoice;
    private final Map<String, Meal> errands = new HashMap<>();
    private final Map<String, Journey> journeys = new HashMap<>();
    private final Map<String, Map<String, Sighting>> neighbors = new HashMap<>();
    private final Map<String, Place> servingPlaces = new LinkedHashMap<>();
    private final java.util.List<String> mealPlaces = new java.util.ArrayList<>();
    private final Map<String, DeferredSpeech> deferredSpeech = new LinkedHashMap<>();
    private long emberConversationUntil;
    private PendingCareReply maraReply;
    private long lastMaraReplyTo = -1;

    record Place(String name, int[] bounds, int[] door, int[] notice, boolean rooms, int[][] containers,
                 String[] original_stock) {}
    record Goal(String intent, String destination) {}
    private static final int MARA_REPLY_WINDOW = 180;
    private static final String OFFERED_BY = "Offered by ";
    record PropMaterial(Item original, Item replacement) {}
    record ReadingDesk(BlockPos pos, String title, String page) {}
    record ReadingLabel(BlockPos pos, String text) {}
    record Tally(String item, int count, String author, String date) {}
    record ReferenceTrial(long askedAt, String requested, String targetSide, String first, String second,
                          String lookedAt, String reachedFor, String outcome, int visibleChecks) {}
    record CareReply(long bidTick, String bidKind, String during) {}
    record CountLook(long saidAt, String voice, Boolean[] visibility) {}
    record ServingLook(HearthResident speaker, String table, Map<String, Integer> count,
                       java.util.List<DisplayEntity.ItemDisplayEntity> targets,
                       java.util.List<DisplayEntity.ItemDisplayEntity> trayRow, CountLook look) {}
    record Event(long tick, String who, String kind, String content, double[] origin, String[] audience, double[] ear,
                 String voice, ReferenceTrial referenceTrial, CareReply careReply, CountLook countLook) {
        Event(long tick, String who, String kind, String content, double[] origin, String[] audience, double[] ear,
              String voice) {
            this(tick, who, kind, content, origin, audience, ear, voice, null, null, null);
        }
    }
    record Order(String resident, String goal, String visit, String say, String carry, String lookAt, String note,
                 String food, String address, boolean seek, boolean encourage, boolean welcome, String audio,
                 String prop, String reference_hand, String compare_with, int speech_ticks, boolean guide_comparison,
                 String comparison_invitation, String show_display, String tally_item, int tally_count, String outing,
                 boolean offer_prop, String invitation_audio, int invitation_ticks, String ask_for,
                 String received_say, String received_audio, int received_ticks, Long reply_to, String reply_kind,
                 Map<String, Integer> observed_servings, Map<String, Integer> prior_servings) {}
    record Dialogue(String line, Place next, long deadline, long leaveAfter, String referent, boolean encourage,
                    boolean welcome, String audio, String prop, String handReference, DisplayPair comparison, int speechTicks,
                    ViewPreparation preparation, DisplayEntity.ItemDisplayEntity display, boolean withEmber,
                    boolean offerProp, ReadingLabel label) {}
    record VoiceLine(String line, String audio, int ticks) {}
    record DeferredSpeech(VoiceLine voice, long deadline) {}
    record PendingCareReply(Event bid, VoiceLine voice) {}
    record PropOffer(String name, long until, ItemStack receivedStack, java.util.List<String> witnesses, VoiceLine reply) {
        boolean received() { return receivedStack != null; }
    }
    static final class Journey {
        final Place destination;
        final boolean withEmber;
        long waitingSince = -1;
        String cupboardPickup;
        Vec3d lastFootstep;
        double approach;
        long welcomesStepsUntil = -1;
        long pickingUpUntil = -1;

        Journey(Place destination, boolean withEmber) {
            this.destination = destination;
            this.withEmber = withEmber;
        }

        boolean waiting() {
            return waitingSince >= 0;
        }
    }
    record SharedAttention(DisplayEntity.ItemDisplayEntity item, double distance, boolean alreadyFacing, long until) {}
    static final class HeldAttention {
        final HearthResident speaker;
        final String item;
        final long ready;
        final long until;
        long lookingSince = -1;
        boolean noticed;

        HeldAttention(HearthResident speaker, String item, long ready, long until) {
            this.speaker = speaker;
            this.item = item;
            this.ready = ready;
            this.until = until;
        }
    }
    record DisplayPair(DisplayEntity.ItemDisplayEntity first, DisplayEntity.ItemDisplayEntity second) {
        boolean intact() {
            return !first.isRemoved() && !second.isRemoved() && !first.getItemStack().isEmpty() && !second.getItemStack().isEmpty();
        }

        String names() {
            return itemName(first) + " and " + itemName(second);
        }

    }
    static final class ViewPreparation {
        final boolean guide;
        final String invitation;
        final String audio;
        final int speechTicks;
        final String requested;
        final VoiceLine receivedReply;
        final Map<String, Integer> observedServings;
        final Map<String, Integer> priorServings;
        BlockPos destination;
        boolean attempted;
        boolean invited;
        long listenUntil;
        long propVisibleAt = -1;

        ViewPreparation(boolean guide, String invitation, String audio, int speechTicks, String requested,
                        VoiceLine receivedReply, Map<String, Integer> observedServings,
                        Map<String, Integer> priorServings) {
            this.guide = guide;
            this.invitation = invitation;
            this.audio = audio;
            this.speechTicks = speechTicks;
            this.requested = requested;
            this.receivedReply = receivedReply;
            this.observedServings = observedServings;
            this.priorServings = priorServings;
        }
    }
    static final class ComparisonChoice {
        final HearthResident speaker;
        final DisplayPair displays;
        final long ready;
        final long until;
        final long askedAt;
        final String requested;
        final String targetSide;
        final String firstName;
        final String secondName;
        final boolean acknowledgeRequestedReach;
        DisplayEntity.ItemDisplayEntity baseline;
        DisplayEntity.ItemDisplayEntity watched;
        long watchingSince;
        int visibleChecks;
        boolean gazeReported;
        String lookedAt;

        ComparisonChoice(HearthResident speaker, DisplayPair displays, long askedAt, long ready,
                         String requested, String targetSide, boolean acknowledgeRequestedReach) {
            this.speaker = speaker;
            this.displays = displays;
            this.ready = ready;
            this.askedAt = askedAt;
            this.requested = requested;
            this.targetSide = targetSide;
            this.acknowledgeRequestedReach = acknowledgeRequestedReach;
            firstName = itemName(displays.first());
            secondName = itemName(displays.second());
            until = ready + 160;
        }

        boolean intact() {
            return displays.intact() && itemName(displays.first()).equals(firstName) && itemName(displays.second()).equals(secondName);
        }
    }
    record Clock(String operation, float rate) {}
    record Pantry(String place, BlockPos cupboard) {}
    record Sighting(long tick, double[] at) {}
    static final class VocalAssembly {
        final long sequence;
        final long began;
        final byte[] bands;
        int received;

        VocalAssembly(VocalPulse first, long tick) {
            sequence = first.sequence();
            began = tick;
            bands = new byte[first.total()];
        }
    }

    static final class Meal {
        final ArrayDeque<Pantry> options;
        final long ends;
        final String recipient;
        final boolean keepForOffering;
        Pantry goingTo;
        double pantryDistance = Double.POSITIVE_INFINITY;
        Vec3d lastSawRecipient;
        Vec3d following;
        long review;
        int search;

        Meal(ArrayDeque<Pantry> options, long ends, String recipient, Vec3d lastSawRecipient, boolean keepForOffering) {
            this.options = options;
            this.ends = ends;
            this.recipient = recipient;
            this.lastSawRecipient = lastSawRecipient;
            this.keepForOffering = keepForOffering;
        }
    }
    static final class Physiology {
        double nourishment = 16.0;
        double chill = 0.0;
        double exertion = 0.0;
        double soreness = 0.0;
    }

    @Override
    public void onInitialize() {
        active = this;
        home = FabricLoader.getInstance().getConfigDir().resolve("hearth");
        readAtlas();
        HearthResident.register();
        ServerEntityEvents.ENTITY_LOAD.register((entity, world) -> {
            if (atlas == null || !world.getRegistryKey().equals(World.OVERWORLD)) return;
            if (entity instanceof VillagerEntity villager) {
                migrateProps(villager.getInventory());
                legacyResidents.addLast(villager);
            } else if (entity instanceof HearthResident resident) {
                migrateProps(resident.getInventory());
                for (var slot : java.util.List.of(EquipmentSlot.MAINHAND, EquipmentSlot.OFFHAND)) {
                    var first = resident.getEquippedStack(slot);
                    var next = migrateProp(first);
                    if (next != first) resident.equipStack(slot, next);
                }
            } else if (entity instanceof ServerPlayerEntity player && hearthBody(player)) {
                migrateProps(player.getInventory());
            } else if (entity instanceof DisplayEntity.ItemDisplayEntity display
                    && display.getCommandTags().contains("hearth_display")) {
                var first = display.getItemStack();
                var next = migrateProp(first);
                if (next != first) display.setItemStack(next);
            } else if (entity instanceof ItemEntity dropped) {
                var first = dropped.getStack();
                var next = migrateProp(first);
                if (next != first) dropped.setStack(next);
            }
        });
        ServerChunkEvents.CHUNK_LOAD.register((world, chunk) -> {
            if (propMaterials.isEmpty() || !world.getRegistryKey().equals(World.OVERWORLD)) return;
            for (Place place : places.values()) {
                for (int[] at : place.containers()) {
                    BlockPos pos = new BlockPos(at[0], at[1], at[2]);
                    if (new ChunkPos(pos).equals(chunk.getPos())) cupboardMaterialsPending.add(pos);
                }
            }
        });
        PayloadTypeRegistry.playC2S().register(VocalPulse.ID, VocalPulse.CODEC);
        PayloadTypeRegistry.playS2C().register(ComfortPulse.ID, ComfortPulse.CODEC);
        ServerPlayNetworking.registerGlobalReceiver(VocalPulse.ID, (pulse, context) -> vocalize(context.player(), pulse));
        ServerLivingEntityEvents.ALLOW_DAMAGE.register((entity, source, amount) ->
            !(hearthBody(entity) && entity.getVehicle() instanceof HearthResident && source.isOf(DamageTypes.IN_WALL)));
        ServerLivingEntityEvents.ALLOW_DEATH.register((entity, source, amount) -> {
            if (!hearthBody(entity)) return true;
            entity.setHealth(1);
            return false;
        });
        ServerTickEvents.END_SERVER_TICK.register(this::update);
        PlayerBlockBreakEvents.BEFORE.register((world, player, pos, state, data) -> {
            if (atlas == null || !world.getRegistryKey().equals(World.OVERWORLD)
                    || !learner.equalsIgnoreCase(player.getName().getString())) return true;
            int verge = atlas.has("verge") ? atlas.get("verge").getAsInt() : 16;
            boolean foundation = pos.getY() <= atlas.get("level").getAsInt() && pos.getX() >= -verge && pos.getZ() >= -verge
                && pos.getX() < atlas.get("width").getAsInt() + verge && pos.getZ() < atlas.get("depth").getAsInt() + verge;
            if (pos.equals(tallyPosition())) return false;
            return !foundation && world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class, new Box(pos),
                item -> (item.getCommandTags().contains(FIXED_DISPLAY) || isServingSurface(item))
                    && item.getBlockPos().equals(pos)).isEmpty();
        });
        UseEntityCallback.EVENT.register((player, world, hand, target, hit) -> {
            if (atlas == null || !(world instanceof ServerWorld) || !learner.equalsIgnoreCase(player.getName().getString())
                    || !(target instanceof HearthResident resident) || !resident.getCommandTags().contains("hearth_resident")) {
                return ActionResult.PASS;
            }
            long tick = world.getTime();
            if (hand == Hand.MAIN_HAND && !world.getTickManager().isFrozen()
                    && player instanceof ServerPlayerEntity ember
                    && acceptOffer((ServerWorld)world, resident, ember)) return ActionResult.SUCCESS;
            if (hand == Hand.MAIN_HAND && !world.getTickManager().isFrozen() && tick - lastReachTick >= 60) {
                lastReachTick = tick;
                String name = resident.getName().getString();
                keep(new Event(tick, "Ember", "gesture", "Reached toward " + name + ".", position(player.getEyePos()),
                               new String[] {name}, null, null));
                if (tick <= maraWelcomesUntil && heldAttention == null && !propOffers.containsKey(name) && name.equals("Mara")
                        && player instanceof ServerPlayerEntity ember) {
                    encourage((ServerWorld)world, resident, ember);
                }
            }
            return ActionResult.SUCCESS;
        });
        UseBlockCallback.EVENT.register((player, world, hand, hit) -> {
            if (hand == Hand.MAIN_HAND && player instanceof ServerPlayerEntity ember
                    && learner.equalsIgnoreCase(ember.getName().getString()) && !world.getTickManager().isFrozen()) {
                observeComparisonReach(ember, hit.getBlockPos());
                var slots = world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class, new Box(hit.getBlockPos()),
                    item -> isServingSurface(item) && item.getBlockPos().equals(hit.getBlockPos()));
                if (!slots.isEmpty()) {
                    useServingSlot(ember, slots.getFirst());
                    return ActionResult.SUCCESS;
                }
                if (hearthBody(ember) && world.getBlockEntity(hit.getBlockPos()) instanceof BarrelBlockEntity barrel) {
                    if (ember.squaredDistanceTo(Vec3d.ofCenter(hit.getBlockPos())) <= 16) useBarrel(ember, barrel);
                    return ActionResult.SUCCESS;
                }
                if (reachForWindfall(ember, hit.getBlockPos())) return ActionResult.SUCCESS;
            }
            return ActionResult.PASS;
        });
        ServerMessageEvents.CHAT_MESSAGE.register((message,sender,params) -> {
            if (atlas == null) return;
            ServerWorld world = sender.getServerWorld();
            String[] hearers = residents(world).values().stream()
                .filter(resident -> resident.squaredDistanceTo(sender) <= 64 && resident.canSee(sender))
                .map(resident -> resident.getName().getString()).toArray(String[]::new);
            keep(new Event(world.getTime(), publicName(sender), "speech",
                shortText(message.getContent().getString(), 105), position(sender.getPos()), hearers, null, null));
        });
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) ->
            dispatcher.register(CommandManager.literal("hearth").requires(source -> source.hasPermissionLevel(4))
                .then(CommandManager.literal("count").executes(context -> {
                    ServerWorld world = context.getSource().getWorld();
                    int count = places.values().stream().mapToInt(place -> stock(world, place)).sum();
                    context.getSource().sendFeedback(() -> Text.literal("Hearth has " + places.size() +
                        " places and " + count + " items in its storerooms."), false);
                    return count;
                }))
                .then(CommandManager.literal("learner")
                    .then(CommandManager.argument("profile", StringArgumentType.word()).executes(context -> {
                        String profile = StringArgumentType.getString(context, "profile");
                        if (!profile.matches("[A-Za-z0-9_]{3,16}")) return 0;
                        try {
                            save(home.resolve("learner.txt"), profile);
                        } catch (IOException failure) {
                            return 0;
                        }
                        learner = profile;
                        context.getSource().sendFeedback(() -> Text.literal("Ember is assigned to this player profile."), false);
                        return 1;
                    })))
                .then(CommandManager.literal("visit")
                    .then(CommandManager.argument("resident", StringArgumentType.word())
                        .then(CommandManager.argument("place", StringArgumentType.greedyString()).executes(context ->
                            apply(context.getSource().getServer(), new Order(StringArgumentType.getString(context, "resident"),
                                "Go on a visit", StringArgumentType.getString(context, "place"), "", "", "", "", "", "", false,
                                false, false, null, null, null, null, 0, false, "", "", "", -1, "", false, null, 0, "",
                                "", null, 0, null, null, null, null)) ? 1 : 0))))));
    }

    private boolean hearthBody(LivingEntity entity) {
        return atlas != null && entity.getWorld().getRegistryKey().equals(World.OVERWORLD)
            && (entity instanceof HearthResident || entity instanceof ServerPlayerEntity player
                && learner.equalsIgnoreCase(player.getName().getString()));
    }

    private ItemStack migrateProp(ItemStack stack) {
        var name = stack.get(DataComponentTypes.CUSTOM_NAME);
        if (name == null) return stack;
        String prop = name.getString();
        var material = propMaterials.get(prop);
        if (material == null || !stack.isOf(material.original())) return stack;
        var replacement = stack.withItem(material.replacement());
        if (migratedProps.add(prop)) {
            LOGGER.info("Updated existing Hearth {} to {}", prop, Registries.ITEM.getId(replacement.getItem()));
        }
        return replacement;
    }

    private void migrateProps(Inventory inventory) {
        for (int slot = 0; slot < inventory.size(); slot++) {
            var first = inventory.getStack(slot);
            var next = migrateProp(first);
            if (next != first) inventory.setStack(slot, next);
        }
    }

    private void readAtlas() {
        Path file = home.resolve("atlas.json");
        if (!Files.isRegularFile(file)) return;
        try {
            atlas = JsonParser.parseString(Files.readString(file)).getAsJsonObject();
            for (JsonElement entry : atlas.getAsJsonArray("places")) {
                Place place = JSON.fromJson(entry, Place.class);
                places.put(place.name(), place);
            }
            if (atlas.has("prop_materials")) {
                for (var entry : atlas.getAsJsonObject("prop_materials").entrySet()) {
                    var materials = entry.getValue().getAsJsonArray();
                    var original = Registries.ITEM.getOrEmpty(Identifier.of(materials.get(0).getAsString()));
                    var replacement = Registries.ITEM.getOrEmpty(Identifier.of(materials.get(1).getAsString()));
                    if (original.isPresent() && replacement.isPresent()) {
                        propMaterials.put(entry.getKey(), new PropMaterial(original.get(), replacement.get()));
                    }
                }
            }
            if (atlas.has("serving_tables")) {
                for (JsonElement entry : atlas.getAsJsonArray("serving_tables")) {
                    Place table = places.get(entry.getAsString());
                    if (table != null) servingPlaces.put(table.name(), table);
                }
            }
            if (atlas.has("meal_pantries")) {
                atlas.getAsJsonArray("meal_pantries").forEach(entry -> mealPlaces.add(entry.getAsString()));
            } else {
                mealPlaces.addAll(java.util.List.of("Mara's Home", "Square", "Kitchen", "Market", "Bakery", "Orchard",
                    "Pottery pantry", "East shelter", "School", "Library", "Garden", "Workshop", "Town Hall"));
            }
            Files.createDirectories(home.resolve("inbox"));
            Path body = home.resolve("learner.txt");
            if (Files.isRegularFile(body)) learner = Files.readString(body).strip();
            Path physiology = home.resolve("bodies.json");
            if (Files.isRegularFile(physiology)) {
                JsonObject saved = JsonParser.parseString(Files.readString(physiology)).getAsJsonObject();
                saved.entrySet().forEach(entry -> bodies.put(entry.getKey(), JSON.fromJson(entry.getValue(), Physiology.class)));
            }
            Path memory = home.resolve("mara-last-saw-ember.json");
            if (Files.isRegularFile(memory)) {
                double[] at = JSON.fromJson(Files.readString(memory), double[].class);
                if (at.length == 3) maraLastSawEmber = new Vec3d(at[0], at[1], at[2]);
            }
            Path neighborMemory = home.resolve("neighbor-memory.json");
            if (Files.isRegularFile(neighborMemory)) {
                var saved = JsonParser.parseString(Files.readString(neighborMemory)).getAsJsonObject();
                for (var entry : saved.entrySet()) {
                    var known = new HashMap<String, Sighting>();
                    for (var seen : entry.getValue().getAsJsonObject().entrySet()) {
                        known.put(seen.getKey(), JSON.fromJson(seen.getValue(), Sighting.class));
                    }
                    neighbors.put(entry.getKey(), known);
                }
            }
            Path lastMeal = home.resolve("mara-last-fed-ember.txt");
            if (Files.isRegularFile(lastMeal)) maraLastFedEmber = Long.parseLong(Files.readString(lastMeal).strip());
            Path lastSeenMeal = home.resolve("mara-last-saw-ember-eat.txt");
            if (Files.isRegularFile(lastSeenMeal)) maraLastSawEmberEat = Long.parseLong(Files.readString(lastSeenMeal).strip());
            Path declined = home.resolve("mara-last-declined-food.txt");
            if (Files.isRegularFile(declined)) maraLastDeclinedFood = Long.parseLong(Files.readString(declined).strip());
            LOGGER.info("Hearth atlas loaded with {} places", places.size());
        } catch (IOException | RuntimeException failure) {
            LOGGER.error("Could not read the Hearth atlas", failure);
        }
    }

    private String publicName(ServerPlayerEntity player) {
        String profile = player.getName().getString();
        return learner.equalsIgnoreCase(profile) ? "Ember" : profile;
    }

    private void update(MinecraftServer server) {
        if (atlas == null) return;
        if (servingLook != null && !server.getTickManager().isFrozen()) {
            observeServingLook(server.getOverworld(), server.getPlayerManager().getPlayer(learner));
        }
        if (server.getTicks() % 10 != 0) {
            if (heldAttention != null && !server.getTickManager().isFrozen()) {
                observeHeldAttention(server.getOverworld(), server.getPlayerManager().getPlayer(learner));
            }
            return;
        }
        try {
            migrateResidents(server.getOverworld());
            try (var files = Files.list(home.resolve("inbox"))) {
                for (Path file : files.filter(p -> p.getFileName().toString().endsWith(".json")).sorted().limit(20).toList()) {
                    boolean clock = file.getFileName().toString().startsWith("clock-");
                    if (!clock && server.getTickManager().isFrozen()) continue;
                    try {
                        String request = Files.readString(file);
                        if (clock) {
                            setClock(server, JSON.fromJson(request, Clock.class));
                        } else {
                            apply(server, JSON.fromJson(request, Order.class));
                        }
                    } catch (IOException | RuntimeException invalid) {
                        LOGGER.warn("Could not apply resident turn {}: {}", file.getFileName(), invalid.getClass().getSimpleName());
                    } finally {
                        Files.deleteIfExists(file);
                    }
                }
            }
            tickBodies(server);
            ServerWorld world = server.getOverworld();
            if (!cupboardMaterialsPending.isEmpty()) {
                // Saving a barrel during its chunk-load callback can wait on the same chunk.
                var cupboards = java.util.List.copyOf(cupboardMaterialsPending);
                cupboardMaterialsPending.clear();
                for (BlockPos pos : cupboards) {
                    ChunkPos where = new ChunkPos(pos);
                    var chunk = world.getChunkManager().getWorldChunk(where.x, where.z);
                    if (chunk != null && chunk.getBlockEntity(pos) instanceof BarrelBlockEntity barrel) {
                        migrateProps(barrel);
                    }
                }
            }
            updateCalendar(world);
            if (!server.getTickManager().isFrozen()) {
                ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
                if (!errands.containsKey("Mara") && world.getTime() < maraSearchingUntil) followEmber(world, ember);
                if (!errands.isEmpty()) {
                    var present = residents(world);
                    for (var plan : errands.entrySet().stream().toList()) {
                        HearthResident actor = present.get(plan.getKey());
                        if (actor != null) continueMeal(world, actor, ember, present, plan.getValue());
                    }
                }
                watchOffers(world, ember);
                continueMaraReply(world, ember);
                continueDialogues(world, ember);
                continueDeferredSpeech(world, ember);
                observeComparisonGaze(world, ember);
                continueJourneys(world, ember);
                observeSharedAttention(world, ember);
                observeHeldAttention(world, ember);
            }
            snapshot(server);
        } catch (IOException failure) {
            LOGGER.warn("Hearth observer state could not be saved: {}", failure.getMessage());
        }
    }

    private void migrateResidents(ServerWorld world) {
        while (!legacyResidents.isEmpty()) {
            VillagerEntity old = legacyResidents.removeFirst();
            if (old.isRemoved()) continue;
            if (!old.getCommandTags().contains("hearth_resident")) {
                old.discard();
                continue;
            }
            HearthResident resident = HearthResident.TYPE.create(world);
            if (resident == null) continue;
            resident.refreshPositionAndAngles(old.getX(), old.getY(), old.getZ(), old.getYaw(), old.getPitch());
            resident.setHeadYaw(old.getHeadYaw());
            resident.setBodyYaw(old.getBodyYaw());
            resident.setCustomName(old.getCustomName());
            resident.setCustomNameVisible(old.isCustomNameVisible());
            resident.setHealth(old.getHealth());
            for (String tag : old.getCommandTags()) resident.addCommandTag(tag);
            for (int slot = 0; slot < old.getInventory().size(); slot++) {
                resident.getInventory().setStack(slot, old.getInventory().getStack(slot).copy());
            }
            if (world.spawnEntity(resident)) {
                for (var passenger : old.getPassengerList()) passenger.startRiding(resident, true);
                old.discard();
                LOGGER.info("Replaced legacy Hearth villager {}", resident.getName().getString());
            }
        }
    }

    private void updateCalendar(ServerWorld world) {
        long tick = world.getTime();
        long slot = tick / (DAY / PHASES.length);
        if (slot == calendarSlot || !(world.getBlockEntity(new BlockPos(31,65,22)) instanceof SignBlockEntity board)) return;
        calendarSlot = slot;
        long day = tick / DAY;
        String phase = PHASES[(int)(slot % PHASES.length)];
        String notice = switch ((int)(day % 7)) {
            case 1, 4 -> "Market day";
            case 3 -> "Open workshop";
            case 5 -> "Story circle";
            default -> SEASONS[(int)((day % 336) / 84)];
        };
        if (phase.equals("Midday")) notice = "Midday table at Square";
        board.setText(board.getFrontText()
            .withMessage(0,Text.literal("Calendar"))
            .withMessage(1,Text.literal("Year " + (1+day/336) + " / Month " + (1+(day%336)/28)))
            .withMessage(2,Text.literal((1+day%28) + " / " + phase))
            .withMessage(3,Text.literal(notice)),true);
    }

    private void walk(ServerWorld world, HearthResident resident, Place place, boolean withEmber) {
        stepOutOfBoat(world, resident);
        String name = resident.getName().getString();
        Journey existing = journeys.get(name);
        if (existing != null && place == existing.destination && withEmber == existing.withEmber
                && (withEmber || !resident.getNavigation().isIdle())) return;
        resident.getNavigation().stop();
        if (!withEmber && inside(resident, place)) {
            journeys.remove(name);
            return;
        }
        journeys.put(name, new Journey(place, withEmber));
        if (withEmber) event(world, resident, "walk", "Started an outing to " + place.name() + " with Ember.");
        else if (startLeg(resident, place, 0.68)) event(world, resident, "walk", place.name());
        else routeUnavailable(world, resident, place);
    }

    private static boolean inside(HearthResident resident, Place place) {
        return inside(resident.getX(), resident.getZ(), place);
    }

    private static boolean inside(double x, double z, Place place) {
        int[] bounds = place.bounds();
        return x >= bounds[0] && x < bounds[2] + 1 && z >= bounds[1] && z < bounds[3] + 1;
    }

    private boolean startLeg(HearthResident resident, Place place, double speed) {
        var navigation = resident.getNavigation();
        int[] door = place.door();
        BlockPos destination = new BlockPos(door[0], door[1], door[2]);
        var path = navigation.findPathTo(destination, 0);
        if (path != null && path.reachesTarget() && navigation.startMovingAlong(path, speed)) return true;
        return startPartialLeg(resident, destination, speed);
    }

    private boolean startPartialLeg(HearthResident resident, BlockPos destination, double speed) {
        var navigation = resident.getNavigation();
        for (Place room : places.values()) {
            if (!room.rooms() || !inside(resident, room) || inside(destination.getX(), destination.getZ(), room)) continue;
            // The reachable way out can be on the side opposite the eventual destination.
            if (leaveRoom(resident, room, speed)) return true;
        }
        Vec3d toward = Vec3d.ofCenter(destination).subtract(resident.getPos()).multiply(1, 0, 1);
        double remaining = toward.length();
        if (remaining < 6) return false;
        Vec3d ahead = toward.normalize();
        Vec3d side = new Vec3d(ahead.z, 0, -ahead.x);
        for (int length : new int[]{20, 12, 7}) {
            Vec3d intermediate = resident.getPos().add(ahead.multiply(Math.min(length, remaining * 0.75)));
            for (int offset : new int[]{0, -5, 5, -9, 9, -14, 14}) {
                Vec3d point = intermediate.add(side.multiply(offset));
                BlockPos next = BlockPos.ofFloored(point.x, destination.getY(), point.z);
                if (next.getSquaredDistance(destination) >= remaining * remaining) continue;
                // A short leg must not strand us inside a room we need to pass.
                if (places.values().stream().anyMatch(room -> room.rooms() && inside(next.getX(), next.getZ(), room)
                        && !inside(destination.getX(), destination.getZ(), room))) continue;
                var leg = navigation.findPathTo(next, 1);
                if (leg != null && leg.reachesTarget() && navigation.startMovingAlong(leg, speed)) return true;
            }
        }
        return false;
    }

    private static boolean leaveRoom(HearthResident resident, Place room, double speed) {
        int[] entry = room.door();
        int[] bounds = room.bounds();
        Direction outside;
        if (entry[0] == bounds[0]) outside = Direction.WEST;
        else if (entry[0] == bounds[2]) outside = Direction.EAST;
        else if (entry[2] == bounds[1]) outside = Direction.NORTH;
        else if (entry[2] == bounds[3]) outside = Direction.SOUTH;
        else return false;
        BlockPos exit = new BlockPos(entry[0], entry[1], entry[2]).offset(outside, 2);
        Direction sideways = outside.rotateYClockwise();
        var options = java.util.stream.Stream.of(exit, exit.offset(sideways), exit.offset(sideways.getOpposite()));
        var route = resident.getNavigation();
        var path = route.findPathToAny(options, 0);
        return path != null && path.reachesTarget() && route.startMovingAlong(path, speed);
    }

    private void routeUnavailable(ServerWorld world, HearthResident resident, Place place) {
        journeys.remove(resident.getName().getString());
        event(world, resident, "walk", "Route unavailable to " + place.name());
    }

    private void continueJourneys(ServerWorld world, ServerPlayerEntity ember) {
        if (journeys.isEmpty()) return;
        var cast = residents(world);
        for (var entry : journeys.entrySet().stream().toList()) {
            String name = entry.getKey();
            Journey journey = entry.getValue();
            HearthResident actor = cast.get(name);
            Dialogue turn = dialogues.get(name);
            if (actor == null || actor.isUsingItem() || errands.containsKey(name) || (turn != null && (turn.prop() != null
                    || turn.display() != null || turn.comparison() != null || turn.handReference() != null
                    || turn.label() != null || servingView(turn.referent()) != null))
                    || (comparisonChoice != null && comparisonChoice.speaker == actor)
                    || propOffers.containsKey(name)) continue;
            Place destination = journey.destination;
            if (journey.pickingUpUntil >= 0) {
                if (world.getTime() >= journey.pickingUpUntil) {
                    journeys.remove(name);
                    maraSearchingUntil = 0;
                    actor.getNavigation().stop();
                    event(world, actor, "carry", "Did not reach Ember to pick her up for " + destination.name() + ".");
                } else if (pickUpEmber(world, actor, ember)) {
                    journeys.remove(name);
                    maraSearchingUntil = 0;
                    walk(world, actor, destination, true);
                }
                continue;
            }
            boolean carrying = journey.withEmber && ember != null && ember.getVehicle() == actor;
            if (journey.withEmber) {
                if (world.getTime() < maraSearchingUntil) {
                    journey.lastFootstep = null;
                    journey.approach = 0;
                    if (!withinFeedingReach(actor, ember)) continue;
                    maraSearchingUntil = 0;
                }
                observeOutingApproach(world, actor, ember, journey);
                double range = journey.waiting() ? 3.25 : 4.5;
                boolean close = carrying || (canSeeEmber(actor, ember) && actor.squaredDistanceTo(ember) <= range * range);
                if (!close) {
                    actor.getNavigation().stop();
                    if (!journey.waiting()) {
                        journey.waitingSince = world.getTime();
                        event(world, actor, "walk", "Waited for Ember on the way to " + destination.name() + ".");
                    }
                    continue;
                }
                if (journey.waiting()) event(world, actor, "walk", "Continued to " + destination.name() + " with Ember.");
                journey.waitingSince = -1;
                actor.getNavigation().setSpeed(carrying ? 0.68 : 0.38);
            }
            if ((turn != null && turn.next() != null) || !actor.getNavigation().isIdle()) continue;
            if (inside(actor, destination)) {
                journeys.remove(name);
                if (journey.cupboardPickup != null && !holdProp(world, actor, journey.cupboardPickup)) {
                    event(world, actor, "cupboard item missing", "Could not find " + journey.cupboardPickup + " at the cupboard.");
                }
                event(world, actor, "walk", "Arrived at " + destination.name() + (journey.withEmber ? " with Ember." : ""));
            } else if (!startLeg(actor, destination, journey.withEmber && !carrying ? 0.38 : 0.68)) {
                routeUnavailable(world, actor, destination);
            }
        }
    }

    private void continueDialogues(ServerWorld world, ServerPlayerEntity ember) {
        if (dialogues.isEmpty()) return;
        Map<String, HearthResident> cast = residents(world);
        long now = world.getTime();
        for (var incoming : dialogues.entrySet().stream().toList()) {
            String name = incoming.getKey();
            Dialogue turn = incoming.getValue();
            HearthResident speaker = cast.get(name);
            Place table = servingView(turn.referent());
            boolean neighborOffer = turn.handReference() != null && turn.referent() != null
                && turn.referent().startsWith(OFFERED_BY);
            HearthResident holder = neighborOffer ? cast.get(turn.referent().substring(OFFERED_BY.length())) : null;
            if (speaker != null && speaker.isUsingItem()) continue;
            if (speaker == null || (turn.leaveAfter() == 0 && now >= turn.deadline())) {
                finishViewGuide(world, speaker, ember, turn.preparation(), true);
                if (speaker != null && turn.leaveAfter() == 0 && turn.prop() != null) {
                    event(world, speaker, "show missed", "Could not bring " + turn.prop() + " into view.");
                }
                if (speaker != null && turn.display() != null) {
                    event(world, speaker, "show missed", "The display did not come into Ember’s view.");
                }
                if (speaker != null && turn.comparison() != null) {
                    event(world, speaker, "comparison missed", "Both objects did not come into Ember’s view.");
                }
                if (speaker != null && marketView(turn.referent())) {
                    event(world, speaker, "counter missed", "The market display did not come into Ember’s view.");
                }
                if (speaker != null && table != null) event(world, speaker, "servings missed", table.name());
                if (speaker != null && turn.label() != null) {
                    event(world, speaker, "label missed", turn.label().text());
                }
                dialogues.remove(name);
            } else if (turn.display() != null && (turn.display().isRemoved() || turn.display().getItemStack().isEmpty())) {
                event(world, speaker, "show missed", "The display object was moved.");
                dialogues.remove(name);
            } else if (turn.comparison() != null && !turn.comparison().intact()) {
                finishViewGuide(world, speaker, ember, turn.preparation(), true);
                event(world, speaker, "comparison missed", "One of the objects was moved.");
                dialogues.remove(name);
            } else if (turn.handReference() != null && !turn.handReference().equals(neighborOffer
                    ? visibleSharedOffer(world, speaker, holder, ember) : visibleEmberHand(world, speaker, ember))) {
                event(world, speaker, "hand reference missed", turn.handReference());
                dialogues.remove(name);
            } else if (turn.leaveAfter() == 0 && turn.prop() != null && !heldName(speaker).equals(turn.prop())) {
                if (!errands.containsKey(name)) approachProp(world, speaker, turn.prop());
            } else if (turn.leaveAfter() == 0 && (turn.prop() != null || (table != null && turn.preparation().guide
                    && !turn.preparation().attempted && ember != null && !ember.hasVehicle())) && !canHear(speaker, ember)
                    && canSeeEmber(speaker, ember) && speaker.getNavigation().isIdle()) {
                approachPosition(speaker, ember.getPos(), 0.55);
            } else if (turn.leaveAfter() == 0 && (canHear(speaker, ember)
                    || (turn.preparation() != null && turn.preparation().guide
                        && ember != null && ember.getVehicle() == speaker))) {
                if (!canTakeSpeechTurn(speaker, ember, now)) continue;
                if ((turn.preparation() != null || turn.handReference() != null)
                        && !unobstructedView(ember)) continue;
                Vec3d sharedHand = neighborOffer && !propOffers.get(holder.getName().getString()).received()
                    ? raisedHandPosition(holder, Vec3d.fromPolar(0, holder.getBodyYaw())) : null;
                if (sharedHand != null && !inCameraFrame(world, ember, ember.getEyePos(), ember.getRotationVec(1), sharedHand)) continue;
                if (turn.preparation() != null && now < turn.preparation().listenUntil) continue;
                var label = turn.label();
                if (label != null) {
                    var board = visibleSign(world, ember, ember.getEyePos());
                    if (board == null || !board.getPos().equals(label.pos())
                            || !label.text().equals(signText(board, board.isPlayerFacingFront(ember), false))) {
                        inviteToView(world, speaker, ember, turn.preparation(), Vec3d.ofCenter(label.pos()));
                        continue;
                    }
                }
                DisplayPair pair = turn.comparison();
                boolean market = marketView(turn.referent());
                if (market && !prepareViewing(world, speaker, ember, marketTargets(world, turn.referent()),
                                               36, true, turn.preparation())) continue;
                var trayRow = table == null ? java.util.List.<DisplayEntity.ItemDisplayEntity>of() : servingSlots(world, table);
                var observedServings = table == null ? null : turn.preparation().observedServings;
                var countTargets = trayRow;
                if (table != null) {
                    boolean fullRowVisible = counterVisible(world, speaker, trayRow);
                    if (observedServings != null) {
                        if (fullRowVisible && !matchesServingCount(trayRow, observedServings)) {
                            finishViewGuide(world, speaker, ember, turn.preparation(), true);
                            event(world, speaker, "servings changed", table.name());
                            dialogues.remove(name);
                            continue;
                        }
                        // To establish absence, Ember needs a view of all the places a portion could be.
                        if (!observedServings.containsValue(0)) {
                            countTargets = trayRow.stream().filter(slot -> !slot.getItemStack().isEmpty()
                                && observedServings.containsKey(itemName(slot))).toList();
                        }
                    }
                    if (!prepareViewing(world, speaker, ember, countTargets.stream().map(slot -> slot.getPos()).toList(),
                            36, true, turn.preparation()) || !fullRowVisible) continue;
                }
                if (pair != null && comparisonChoice != null) continue;
                if (pair != null && !prepareViewing(world, speaker, ember,
                    java.util.List.of(pair.first().getPos(), pair.second().getPos()),
                    turn.preparation().requested.isEmpty() ? 49 : REFERENCE_REACH_SQUARED, false, turn.preparation())) continue;
                var display = turn.display();
                if (display != null && !displayInFrame(world, speaker, ember, display)) {
                    if (showableDisplay(world, speaker, ember, display)) {
                        inviteToView(world, speaker, ember, turn.preparation(), display.getPos());
                    }
                    continue;
                }
                if (turn.prop() != null) {
                    if (name.equals("Mara")) maraSearchingUntil = 0;
                    boolean tryClose = !ember.hasVehicle()
                        && now < turn.deadline() - PROP_PRESENTATION_TICKS + CLOSE_SHOW_TICKS;
                    if (!presentInView(world, speaker, ember, turn.prop(), turn.preparation(), tryClose)) {
                        if (turn.preparation().propVisibleAt != now) {
                            inviteToView(world, speaker, ember, turn.preparation(), ember.getEyePos());
                        }
                        continue;
                    }
                }
                if (!errands.containsKey(name) && !(name.equals("Mara") && now < maraSearchingUntil)
                        && (turn.prop() != null || !journeys.containsKey(name))) {
                    speaker.getNavigation().stop();
                }
                if (turn.encourage()) encourage(world, speaker, ember);
                if (turn.welcome() && name.equals("Mara") && (pair == null || turn.preparation().requested.isEmpty())) {
                    Journey outing = journeys.get(name);
                    if (outing != null && outing.withEmber && outing.waiting() && turn.prop() == null && display == null
                            && pair == null && turn.handReference() == null) {
                        outing.welcomesStepsUntil = now + turn.speechTicks() + 100;
                    } else {
                        maraWelcomesUntil = now + 100;
                    }
                }
                if (label != null) {
                    event(world, speaker, "read label", label.text());
                } else if (turn.handReference() != null) {
                    speaker.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, sharedHand != null ? sharedHand : ember.getEyePos());
                    if (sharedHand != null) speaker.swingHand(Hand.MAIN_HAND);
                    event(world, speaker, neighborOffer ? "neighbor hand reference" : "hand reference", turn.handReference());
                } else if (display != null) {
                    speaker.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, display.getPos());
                    speaker.swingHand(Hand.MAIN_HAND);
                    event(world, speaker, "showed display", display.getItemStack().getName().getString());
                    if (name.equals("Mara")) {
                        sharedAttention = new SharedAttention(display, ember.distanceTo(display),
                            faces(ember, display.getPos()), now + turn.speechTicks() + 100);
                    }
                } else if (pair != null) {
                    String requested = turn.preparation().requested;
                    // Ember hears through a 24-tick audio buffer and receives the next sample on her own clock.
                    long ready = now + turn.speechTicks() + 30;
                    comparisonChoice = new ComparisonChoice(speaker, pair, now, ready, requested,
                        targetSide(ember, pair, requested), turn.welcome());
                    if (!requested.isEmpty() && name.equals("Mara")) maraWelcomesUntil = now - 1;
                    event(world, speaker, "compared", pair.names());
                } else if (market) {
                    point(world, speaker, turn.referent(), ember);
                    event(world, speaker, "counter view", marketViewRecord(world, turn.referent()));
                } else if (table != null) {
                    Vec3d center = countTargets.getFirst().getPos().lerp(countTargets.getLast().getPos(), 0.5);
                    speaker.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, center);
                    speaker.swingHand(Hand.MAIN_HAND);
                    event(world, speaker, observedServings == null ? "servings view" : "counted portions",
                        table.name() + " " + (observedServings == null ? marketCounts(trayRow) : observedServings));
                    var priorServings = turn.preparation().priorServings;
                    if (priorServings != null && observedServings != null) {
                        event(world, speaker, "rechecked count",
                            table.name() + " " + priorServings + " before, " + observedServings + " now");
                    }
                    if (observedServings != null && turn.audio() != null && !turn.audio().isBlank()) {
                        servingLook = new ServingLook(speaker, table.name(), observedServings, countTargets, trayRow,
                            new CountLook(now, turn.audio(), new Boolean[turn.speechTicks() + 4]));
                        observeServingLook(world, ember);
                    }
                } else if (turn.prop() == null) point(world, speaker, turn.referent(), ember);
                speak(world, speaker, turn.line(), turn.audio(), turn.speechTicks());
                // Keep the raised prop visible while the buffered speech actually reaches Ember.
                long afterSpeech = now + turn.speechTicks() + (turn.prop() == null && label == null ? 20 : 40);
                if (turn.prop() != null) speaker.showHeldObject(afterSpeech);
                if (turn.offerProp() && !ember.hasVehicle() && ember.getMainHandStack().isEmpty()) {
                    long until = afterSpeech + 340;
                    propOffers.put(name, new PropOffer(turn.prop(), until, null, java.util.List.of(), turn.preparation().receivedReply));
                    speaker.showHeldObject(until);
                    event(world, speaker, "offered object", turn.prop());
                }
                if (name.equals("Mara") && turn.welcome() && turn.prop() != null) {
                    heldAttention = new HeldAttention(speaker, turn.prop(), now + 24, maraWelcomesUntil);
                }
                dialogues.put(name, new Dialogue(turn.line(), turn.next(), turn.deadline(),
                    afterSpeech, null, false, false, null, turn.prop(), null, null, 0, null, null, turn.withEmber(), false, label));
                if (name.equals("Mara") && turn.next() != null) maraSearchingUntil = 0;
            } else if (turn.leaveAfter() != 0 && now >= turn.leaveAfter()) {
                if (turn.next() != null && !errands.containsKey(name)) walk(world, speaker, turn.next(), turn.withEmber());
                dialogues.remove(name);
            }
        }
    }

    private boolean prepareViewing(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                                   java.util.List<Vec3d> targets, double rangeSquared, boolean market,
                                   ViewPreparation preparation) {
        if (targets.isEmpty()) return false;
        if (preparation.destination != null) {
            if (ember.getVehicle() == speaker && !speaker.getNavigation().isIdle()
                    && speaker.squaredDistanceTo(Vec3d.ofBottomCenter(preparation.destination)) > 0.8) return false;
            finishViewGuide(world, speaker, ember, preparation, !market);
        }
        Vec3d eye = ember.getEyePos();
        Vec3d facing = ember.getRotationVec(1);
        boolean allVisible = (market || !ember.hasVehicle()) && canHear(speaker, ember) && targets.stream()
            .allMatch(target -> ember.squaredDistanceTo(target) <= rangeSquared && (market
                ? inCameraFrame(world, ember, eye, facing, target) : inView(world, ember, target))
                && clearOfBodies(world, ember, eye, target));
        if (allVisible) return true;
        Vec3d center = targets.stream().reduce(Vec3d.ZERO, Vec3d::add).multiply(1.0 / targets.size());
        if (preparation.guide && !preparation.attempted && (ember.getVehicle() == speaker || canSeeEmber(speaker, ember))
                && (ember.getVehicle() == null || ember.getVehicle() == speaker)
                && (ember.getVehicle() == speaker || !roomToSee(world, ember, eye, targets, center, rangeSquared, market))) {
            if (!withinFeedingReach(speaker, ember)) {
                if (speaker.getNavigation().isIdle()) approachPosition(speaker, ember.getPos(), 0.55);
                return false;
            }
            preparation.attempted = true;
            preparation.destination = startViewGuide(world, speaker, ember, targets, center, rangeSquared, market);
            if (preparation.destination != null) {
                inviteToView(world, speaker, ember, preparation, center);
                return false;
            }
        }
        inviteToView(world, speaker, ember, preparation, center);
        return false;
    }

    private void inviteToView(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                              ViewPreparation preparation, Vec3d target) {
        if (preparation != null && !preparation.invited && !preparation.invitation.isEmpty() && canHear(speaker, ember)) {
            preparation.invited = true;
            preparation.listenUntil = world.getTime() + preparation.speechTicks + 12;
            speaker.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, target);
            speaker.swingHand(Hand.MAIN_HAND);
            event(world, speaker, "look invitation", preparation.invitation);
            speak(world, speaker, preparation.invitation, preparation.audio, preparation.speechTicks);
        }
    }

    private BlockPos startViewGuide(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                                    java.util.List<Vec3d> targets, Vec3d center, double rangeSquared, boolean market) {
        Vec3d axis = targets.size() == 1 ? new Vec3d(1, 0, 0)
            : targets.getLast().subtract(targets.getFirst()).multiply(1, 0, 1).normalize();
        Vec3d side = new Vec3d(-axis.z, 0, axis.x);
        var candidates = new java.util.ArrayList<BlockPos>();
        for (double distance : new double[]{2.7, 3.7, 4.7}) {
            for (int sign : new int[]{1, -1}) {
                for (int offset : new int[]{0, -1, 1}) {
                    Vec3d foot = center.add(side.multiply(sign * distance)).add(axis.multiply(offset));
                    BlockPos pos = BlockPos.ofFloored(foot);
                    if (!candidates.contains(pos)) candidates.add(pos);
                }
            }
        }
        // Put the objects in front of Ember's current gaze if there is a reachable place to do so.
        // Her camera remains under her own control during and after the carry.
        Vec3d gaze = ember.getRotationVec(1);
        candidates.sort(Comparator.comparingDouble(pos -> {
            Vec3d feet = Vec3d.ofBottomCenter(pos);
            Vec3d towardObjects = center.subtract(feet.add(0, 1.62, 0)).normalize();
            return 10 * (1 - gaze.dotProduct(towardObjects)) + 0.15 * Math.sqrt(speaker.squaredDistanceTo(feet));
        }));
        var navigation = speaker.getNavigation();
        for (BlockPos pos : candidates) {
            if (!world.getBlockState(pos.down()).isSideSolidFullSquare(world, pos.down(), Direction.UP)
                    || !world.getBlockState(pos).getCollisionShape(world, pos).isEmpty()
                    || !world.getBlockState(pos.up()).getCollisionShape(world, pos.up()).isEmpty()
                    || !roomToSee(world, ember, Vec3d.ofBottomCenter(pos).add(0, 1.62, 0), targets, center, rangeSquared, market)) continue;
            var path = navigation.findPathTo(pos, 0);
            if (path == null || !path.reachesTarget()) continue;
            if (!navigation.startMovingAlong(path, 0.58)) continue;
            if (ember.getVehicle() != speaker) {
                if (!ember.startRiding(speaker, true)) {
                    navigation.stop();
                    return null;
                }
                ember.setSneaking(false);
            }
            journeys.remove(speaker.getName().getString());
            maraSearchingUntil = 0;
            event(world, speaker, "carry", "Mara carried Ember toward a place to see the displays.");
            return pos;
        }
        return null;
    }

    private void finishViewGuide(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                                 ViewPreparation preparation, boolean setDown) {
        if (preparation == null || preparation.destination == null) return;
        preparation.destination = null;
        if (speaker == null) return;
        if (!errands.containsKey(speaker.getName().getString()) && !journeys.containsKey(speaker.getName().getString())) {
            speaker.getNavigation().stop();
        }
        if (!setDown || ember == null || ember.getVehicle() != speaker) return;
        ember.stopRiding();
        event(world, speaker, "carry", "Mara set Ember down near the displays.");
    }

    private static boolean roomToSee(ServerWorld world, ServerPlayerEntity ember, Vec3d eye,
                                     java.util.List<Vec3d> targets, Vec3d center, double rangeSquared, boolean market) {
        Vec3d facing = center.subtract(eye).normalize();
        return targets.stream().allMatch(target -> eye.squaredDistanceTo(target) <= rangeSquared && (market
            ? inCameraFrame(world, ember, eye, facing, target)
            : facing.dotProduct(target.subtract(eye).normalize()) >= 0.85 && visibleFrom(world, ember, eye, target)));
    }

    private static boolean inCameraFrame(ServerWorld world, ServerPlayerEntity ember, Vec3d eye, Vec3d facing, Vec3d target) {
        // The Hearth client renders its 70-degree field of view at 16:9.
        Vec3d offset = target.subtract(eye);
        double depth = offset.dotProduct(facing);
        if (depth <= 0) return false;
        Vec3d right = new Vec3d(facing.z, 0, -facing.x).normalize();
        if (right.lengthSquared() < 0.5) right = Vec3d.fromPolar(0, ember.getYaw() - 90);
        Vec3d up = facing.crossProduct(right);
        double height = depth * Math.tan(Math.toRadians(35));
        return Math.abs(right.dotProduct(offset)) <= height * 16 / 9
            && Math.abs(up.dotProduct(offset)) <= height && visibleFrom(world, ember, eye, target);
    }

    private static boolean visibleFrom(ServerWorld world, LivingEntity viewer, Vec3d eye, Vec3d target) {
        return world.raycast(new RaycastContext(eye, target, RaycastContext.ShapeType.COLLIDER,
                             RaycastContext.FluidHandling.NONE, viewer)).getType() == HitResult.Type.MISS;
    }

    private static boolean clearOfBodies(ServerWorld world, LivingEntity viewer, Vec3d eye, Vec3d target) {
        return world.getOtherEntities(viewer, new Box(eye, target).expand(0.1), body -> body instanceof LivingEntity
            && !body.isSpectator() && !body.isInvisible()
            && (body.getBoundingBox().contains(eye) || body.getBoundingBox().raycast(eye, target).isPresent())).isEmpty();
    }

    private void observeServingLook(ServerWorld world, ServerPlayerEntity ember) {
        var check = servingLook;
        var look = check.look();
        long now = world.getTime();
        long offset = now - look.saidAt();
        if (offset < 0 || offset >= look.visibility().length) {
            keep(new Event(now, check.speaker().getName().getString(), "count observation", check.table(),
                position(check.speaker().getEyePos()), new String[0], null, null, null, null, look));
            servingLook = null;
            return;
        }
        if (ember == null || !ember.isAlive()) return;
        Vec3d eye = ember.getEyePos();
        Vec3d facing = ember.getRotationVec(1);
        boolean clear = unobstructedView(ember) && matchesServingCount(check.trayRow(), check.count())
            && matchesServingCount(check.targets(), check.count())
            && check.targets().stream().allMatch(slot -> !slot.isRemoved() && ember.squaredDistanceTo(slot) <= 36
                && inCameraFrame(world, ember, eye, facing, slot.getPos()) && clearOfBodies(world, ember, eye, slot.getPos()));
        look.visibility()[(int)offset] = clear;
    }

    private static boolean showableDisplay(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                                           DisplayEntity.ItemDisplayEntity display) {
        return ember.squaredDistanceTo(display) <= 20.25 && speaker.canSee(display)
            && visibleFrom(world, ember, ember.getEyePos(), display.getPos());
    }

    private static boolean displayInFrame(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember,
                                          DisplayEntity.ItemDisplayEntity display) {
        return ember.squaredDistanceTo(display) <= 20.25 && speaker.canSee(display)
            && inCameraFrame(world, ember, ember.getEyePos(), ember.getRotationVec(1), display.getPos())
            && clearOfBodies(world, ember, ember.getEyePos(), display.getPos());
    }

    private DisplayPair findComparison(ServerWorld world, HearthResident resident, ServerPlayerEntity ember,
                                       String first, String second, boolean requested) {
        var items = exhibits(world, resident);
        DisplayPair nearest = null;
        boolean nearestInView = false;
        double best = Double.POSITIVE_INFINITY;
        for (var left : items) {
            if (!left.getItemStack().getName().getString().equals(first)) continue;
            for (var right : items) {
                if (!canCompare(left, right) || !right.getItemStack().getName().getString().equals(second)) continue;
                double distance = resident.squaredDistanceTo(left) + resident.squaredDistanceTo(right);
                boolean pairInView = requested && canHear(resident, ember) && canReachInView(world, ember, left)
                    && canReachInView(world, ember, right);
                if ((!nearestInView && pairInView) || (nearestInView == pairInView && distance < best)) {
                    best = distance;
                    nearest = new DisplayPair(left, right);
                    nearestInView = pairInView;
                }
            }
        }
        return nearest;
    }

    private static boolean canCompare(DisplayEntity.ItemDisplayEntity first, DisplayEntity.ItemDisplayEntity second) {
        return !first.getBlockPos().equals(second.getBlockPos()) && first.squaredDistanceTo(second) <= 9;
    }

    private static boolean canReachInView(ServerWorld world, ServerPlayerEntity ember, DisplayEntity.ItemDisplayEntity item) {
        return !ember.hasVehicle() && unobstructedView(ember) && ember.squaredDistanceTo(item) <= REFERENCE_REACH_SQUARED
            && inView(world, ember, item.getPos()) && clearOfBodies(world, ember, ember.getEyePos(), item.getPos());
    }

    private static String itemName(DisplayEntity.ItemDisplayEntity item) {
        return item.getItemStack().getName().getString();
    }

    private static String words(String text) {
        return text.toLowerCase(java.util.Locale.ROOT).replaceAll("[^\\p{L}\\p{N}]+", " ").strip();
    }

    private static String referenceTarget(DisplayPair pair, String requested, String line, String audio, String invitation) {
        if (pair == null || requested.isEmpty() || audio == null || audio.isBlank()) return "";
        if (!invitation.isEmpty() && !words(invitation).equals("look at these")) return "";
        String first = " " + words(itemName(pair.first())) + " ";
        String second = " " + words(itemName(pair.second())) + " ";
        if ((first.contains(second) || second.contains(first))
                || (!requested.equals(itemName(pair.first())) && !requested.equals(itemName(pair.second())))) return "";
        String noun = java.util.regex.Pattern.quote(words(requested));
        return words(line).matches("(?:(?:can|could|would) you )?(?:touch|reach for) (?:the |a )?" + noun
            + "(?: please)?") ? requested : "";
    }

    private static String targetSide(ServerPlayerEntity ember, DisplayPair pair, String requested) {
        if (requested.isEmpty()) return "";
        Vec3d facing = ember.getRotationVec(1);
        Vec3d right = new Vec3d(-facing.z, 0, facing.x).normalize();
        Vec3d leftView = pair.first().getPos().subtract(ember.getEyePos());
        Vec3d rightView = pair.second().getPos().subtract(ember.getEyePos());
        double offset = right.dotProduct(leftView) / leftView.dotProduct(facing)
            - right.dotProduct(rightView) / rightView.dotProduct(facing);
        if (!itemName(pair.first()).equals(requested)) offset = -offset;
        if (Math.abs(offset) < 0.035) return "aligned";
        return offset > 0 ? "right" : "left";
    }

    private void finishReferenceTrial(ServerWorld world, ComparisonChoice choice, String reachedFor, String outcome) {
        if (choice.requested.isEmpty()) return;
        if (choice.visibleChecks == 0 && !outcome.equals("interrupted")) outcome = "no shared view";
        var trial = new ReferenceTrial(choice.askedAt, choice.requested, choice.targetSide,
            choice.firstName, choice.secondName, choice.lookedAt, reachedFor, outcome, choice.visibleChecks);
        keep(new Event(world.getTime(), choice.speaker.getName().getString(), "reference trial", outcome,
            position(choice.speaker.getPos()), new String[0], null, null, trial, null, null));
    }

    private void observeComparisonReach(ServerPlayerEntity ember, BlockPos support) {
        ComparisonChoice choice = comparisonChoice;
        if (choice == null || ember.getVehicle() != null) return;
        ServerWorld world = ember.getServerWorld();
        long now = world.getTime();
        DisplayPair pair = choice.displays;
        if (now < choice.ready || now >= choice.until || !choice.intact() || !choice.speaker.isAlive()
                || choice.speaker.getWorld() != world || !canHear(choice.speaker, ember)) return;
        for (var item : java.util.List.of(pair.first(), pair.second())) {
            if (!support.equals(item.getBlockPos()) || ember.squaredDistanceTo(item) > REFERENCE_REACH_SQUARED
                    || !inView(world, ember, item.getPos()) || !choice.speaker.canSee(item)) continue;
            if (choice.visibleChecks == 0 && canReachInView(world, ember, pair.first())
                    && canReachInView(world, ember, pair.second())) choice.visibleChecks++;
            comparisonResponse(world, ember, choice, item, "comparison reach", "Reached");
            String reached = itemName(item);
            finishReferenceTrial(world, choice, reached, reached.equals(choice.requested) ? "requested" : "other");
            comparisonChoice = null;
            return;
        }
    }

    private void observeComparisonGaze(ServerWorld world, ServerPlayerEntity ember) {
        ComparisonChoice choice = comparisonChoice;
        if (choice == null) return;
        long now = world.getTime();
        if (ember == null || !ember.isAlive() || !choice.intact() || !choice.speaker.isAlive()) {
            finishReferenceTrial(world, choice, null, "interrupted");
            comparisonChoice = null;
            return;
        }
        if (!choice.requested.isEmpty() && (!canHear(choice.speaker, ember) || !unobstructedView(ember) || ember.hasVehicle())) {
            finishReferenceTrial(world, choice, null, "interrupted");
            comparisonChoice = null;
            return;
        }
        if (now >= choice.until) {
            finishReferenceTrial(world, choice, null, "no reach");
            comparisonChoice = null;
            return;
        }
        if (!canHear(choice.speaker, ember) || !unobstructedView(ember)) return;
        Vec3d eye = ember.getEyePos();
        Vec3d facing = ember.getRotationVec(1);
        var left = choice.displays.first();
        var right = choice.displays.second();
        if (!choice.requested.isEmpty() && now >= choice.ready
                && canReachInView(world, ember, left) && canReachInView(world, ember, right)) choice.visibleChecks++;
        if (choice.gazeReported) return;
        double first = facing.dotProduct(left.getPos().subtract(eye).normalize());
        double second = facing.dotProduct(right.getPos().subtract(eye).normalize());
        DisplayEntity.ItemDisplayEntity aimed = null;
        if (Math.max(first, second) >= 0.97 && Math.abs(first - second) >= 0.012) {
            var candidate = first > second ? left : right;
            if (inView(world, ember, candidate.getPos()) && choice.speaker.canSee(candidate)) aimed = candidate;
        }
        if (now < choice.ready) {
            choice.baseline = aimed;
        } else if (choice.watched != aimed) {
            choice.watched = aimed;
            choice.watchingSince = now;
        } else if (aimed != null && aimed != choice.baseline && now - choice.watchingSince >= 8) {
            comparisonResponse(world, ember, choice, aimed, "comparison gaze", "Looked");
            choice.lookedAt = itemName(aimed);
            choice.gazeReported = true;
        }
    }

    private void comparisonResponse(ServerWorld world, ServerPlayerEntity ember, ComparisonChoice choice,
                                    DisplayEntity.ItemDisplayEntity target, String kind, String action) {
        keep(new Event(world.getTime(), "Ember", kind, action + " toward the " + target.getItemStack().getName().getString()
            + " while comparing " + choice.displays.names() + ".", position(ember.getEyePos()),
            new String[]{choice.speaker.getName().getString()}, null, null));
        if (choice.requested.isEmpty()) {
            if (world.getTime() <= maraWelcomesUntil) encourage(world, choice.speaker, ember);
        } else if (choice.acknowledgeRequestedReach && kind.equals("comparison reach") && choice.requested.equals(itemName(target))) {
            encourage(world, choice.speaker, ember);
        }
    }

    private void approachProp(ServerWorld world, HearthResident actor, String name) {
        if (holdProp(world, actor, name) || !actor.getNavigation().isIdle()) return;
        for (var display : exhibits(world, actor)) {
            if (display.getCommandTags().contains(FIXED_DISPLAY)) continue;
            if (!name.equals(display.getItemStack().getName().getString())) continue;
            var route = actor.getNavigation();
            BlockPos stand = BlockPos.ofFloored(display.getPos());
            var path = route.findPathToAny(Direction.Type.HORIZONTAL.stream().map(stand::offset), 0);
            if (path != null && path.reachesTarget() && route.startMovingAlong(path, 0.55)) return;
        }
    }

    private static boolean inView(ServerWorld world, ServerPlayerEntity viewer, Vec3d target) {
        Vec3d from = viewer.getEyePos();
        return viewer.getRotationVec(1).dotProduct(target.subtract(from).normalize()) >= 0.85
            && visibleFrom(world, viewer, from, target);
    }

    private static String visibleEmberHand(ServerWorld world, HearthResident viewer, ServerPlayerEntity ember) {
        if (ember == null || !ember.isAlive() || ember.getVehicle() == viewer || viewer.squaredDistanceTo(ember) > 12.25
                || ember.getMainHandStack().isEmpty() || !viewer.canSee(ember)) return "";
        Vec3d forward = Vec3d.fromPolar(0, ember.getBodyYaw());
        double side = ember.getMainArm() == Arm.RIGHT ? 0.28 : -0.28;
        Vec3d hand = ember.getEyePos().add(0, -0.68, 0).add(forward.multiply(0.36))
            .add(new Vec3d(-forward.z, 0, forward.x).multiply(side));
        var ray = world.raycast(new RaycastContext(viewer.getEyePos(), hand, RaycastContext.ShapeType.COLLIDER,
                                                  RaycastContext.FluidHandling.NONE, viewer));
        return ray.getType() == HitResult.Type.MISS ? heldName(ember) : "";
    }

    private boolean presentInView(ServerWorld world, HearthResident actor, ServerPlayerEntity ember, String prop,
                                  ViewPreparation preparation, boolean tryClose) {
        if (!heldName(actor).equals(prop)) return false;
        Vec3d toward = ember.getEyePos().subtract(actor.getEyePos()).multiply(1, 0, 1).normalize();
        Vec3d hand = raisedHandPosition(actor, toward);
        Vec3d eye = ember.getEyePos();
        double distanceLimit = tryClose ? CLOSE_SHOW_DISTANCE_SQUARED : 6.25;
        double distance = actor.squaredDistanceTo(ember);
        if (distance >= MIN_SHOW_DISTANCE_SQUARED && distance <= distanceLimit
                && visibleFrom(world, ember, eye, hand)) {
            actor.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, ember.getEyePos());
            actor.setBodyYaw(actor.getYaw());
            long now = world.getTime();
            boolean handUp = actor.showHeldObject(now + 20);
            if (inCameraFrame(world, ember, eye, ember.getRotationVec(1), hand)
                    && ember.getRotationVec(1).dotProduct(hand.subtract(eye).normalize()) >= 0.90) {
                actor.getNavigation().stop();
                boolean heldInView = preparation.propVisibleAt == now - 10;
                preparation.propVisibleAt = now;
                if (!handUp || !heldInView) return false;
                event(world, actor, "showed", prop);
                return true;
            }
        }
        if (!actor.getNavigation().isIdle() || !canSeeEmber(actor, ember) || ember.getVehicle() == actor) return false;
        Vec3d ahead = ember.getRotationVec(1).multiply(1, 0, 1).normalize();
        Vec3d sideways = new Vec3d(-ahead.z, 0, ahead.x);
        var route = actor.getNavigation();
        for (int side : new int[]{0, -1, 1}) {
            Vec3d place = ember.getPos().add(ahead.multiply(tryClose ? 1.65 : 1.9)).add(sideways.multiply(side * 0.8));
            if (!inCameraFrame(world, ember, eye, ember.getRotationVec(1), place.add(0, 1.0, 0))) continue;
            var path = route.findPathTo(BlockPos.ofFloored(place), 0);
            if (path != null && path.reachesTarget() && route.startMovingAlong(path, 0.55)) return false;
        }
        if (actor.squaredDistanceTo(ember) > distanceLimit) approachPosition(actor, ember.getPos(), 0.55);
        return false;
    }

    private static Vec3d raisedHandPosition(HearthResident actor, Vec3d forward) {
        double handSide = actor.getMainArm() == Arm.RIGHT ? 0.31 : -0.31;
        Vec3d shoulder = new Vec3d(-forward.z, 0, forward.x).multiply(handSide);
        return actor.getEyePos().add(0, -0.36, 0).add(forward.multiply(0.58)).add(shoulder);
    }

    private String visibleSharedOffer(ServerWorld world, HearthResident speaker, HearthResident holder,
                                      ServerPlayerEntity ember) {
        if (holder == null || holder == speaker) return "";
        var offer = propOffers.get(holder.getName().getString());
        if (offer == null || world.getTime() >= offer.until()) return "";
        if (offer.received()) {
            return ember != null && ember.getMainHandStack() == offer.receivedStack()
                    && offer.witnesses().contains(speaker.getName().getString()) ? visibleEmberHand(world, speaker, ember) : "";
        }
        if (!holder.handRaised() || speaker.squaredDistanceTo(holder) > 20.25 || !offer.name().equals(heldName(holder))) return "";
        Vec3d hand = raisedHandPosition(holder, Vec3d.fromPolar(0, holder.getBodyYaw()));
        return visibleFrom(world, speaker, speaker.getEyePos(), hand) ? offer.name() : "";
    }

    private void observeHeldAttention(ServerWorld world, ServerPlayerEntity ember) {
        HeldAttention moment = heldAttention;
        if (moment == null) return;
        long now = world.getTime();
        var actor = moment.speaker;
        if (ember == null || !ember.isAlive() || ember.hasVehicle() || !actor.isAlive() || now > moment.until
                || !actor.handRaised() || !moment.item.equals(heldName(actor)) || !canHear(actor, ember)) {
            heldAttention = null;
            return;
        }
        if (moment.noticed || now < moment.ready) return;
        Vec3d hand = raisedHandPosition(actor, Vec3d.fromPolar(0, actor.getBodyYaw()));
        if (!unobstructedView(ember) || !faces(ember, hand)
                || !visibleFrom(world, ember, ember.getEyePos(), hand)) {
            moment.lookingSince = -1;
            return;
        }
        if (moment.lookingSince < 0) moment.lookingSince = now;
        if (now - moment.lookingSince < 8) return;
        moment.noticed = true;
        keep(new Event(now, "Ember", "held attention", "Kept looking at the " + moment.item + " in Mara’s hand.",
            position(ember.getEyePos()), new String[]{"Mara"}, null, null));
        encourage(world, actor, ember);
    }

    private boolean acceptOffer(ServerWorld world, HearthResident giver, ServerPlayerEntity ember) {
        String name = giver.getName().getString();
        var offer = propOffers.get(name);
        long tick = world.getTime();
        if (offer == null || offer.received() || tick >= offer.until() || ember.hasVehicle()
                || !withinFeedingReach(giver, ember) || !ember.getMainHandStack().isEmpty()
                || !offer.name().equals(heldName(giver))) return false;
        var witnesses = new java.util.ArrayList<String>();
        witnesses.add(name);
        for (var neighbor : residents(world).entrySet()) {
            if (canHear(neighbor.getValue(), ember) && !visibleSharedOffer(world, neighbor.getValue(), giver, ember).isEmpty()) {
                witnesses.add(neighbor.getKey());
            }
        }
        ItemStack held = giver.getMainHandStack();
        ItemStack received = held.split(1);
        ember.setStackInHand(Hand.MAIN_HAND, received);
        if (held.isEmpty()) giver.equipStack(EquipmentSlot.MAINHAND, ItemStack.EMPTY);
        propOffers.put(name, new PropOffer(offer.name(), tick + 140, received, witnesses, offer.reply()));
        giver.lowerHand();
        lastReachTick = tick;
        keep(new Event(tick, "Ember", "received object", "Reached for and took " + offer.name() + " from " + name + ".",
            position(ember.getEyePos()), witnesses.toArray(String[]::new), null, null));
        if (name.equals("Mara")) encourage(world, giver, ember);
        return true;
    }

    private void watchOffers(ServerWorld world, ServerPlayerEntity ember) {
        if (propOffers.isEmpty()) return;
        var cast = residents(world);
        propOffers.entrySet().removeIf(entry -> {
            HearthResident giver = cast.get(entry.getKey());
            var offer = entry.getValue();
            boolean ended = giver == null || !canHear(giver, ember) || ember.hasVehicle() || world.getTime() >= offer.until()
                || (!offer.received() && !offer.name().equals(heldName(giver)));
            if (ended && giver != null && !offer.received()) {
                giver.lowerHand();
                if (offer.name().equals(heldName(giver))) {
                    event(world, giver, "offer ended", "Lowered the " + offer.name() + " before Ember took it.");
                }
            }
            if (!ended && offer.received() && offer.reply() != null && canTakeSpeechTurn(giver, ember, world.getTime())) {
                VoiceLine reply = offer.reply();
                event(world, giver, "named handoff", offer.name());
                speak(world, giver, reply.line(), reply.audio(), reply.ticks());
                entry.setValue(new PropOffer(offer.name(), offer.until(), offer.receivedStack(), offer.witnesses(), null));
            }
            return ended;
        });
    }

    private void encourage(ServerWorld world, HearthResident speaker, ServerPlayerEntity ember) {
        if (!speaker.getName().getString().equals("Mara") || !withinFeedingReach(speaker, ember)
                || !ServerPlayNetworking.canSend(ember, ComfortPulse.ID)) return;
        var recent = events.descendingIterator();
        while (recent.hasNext()) {
            Event response = recent.next();
            if (response.tick() <= lastEncouragedResponse || world.getTime() - response.tick() > 120) break;
            if (response.who().equals("Ember")
                    && java.util.List.of("attention", "gesture", "vocal", "comparison reach", "comparison gaze", "approach",
                        "received object", "held attention").contains(response.kind())
                    && java.util.Arrays.asList(response.audience()).contains("Mara")) {
                lastEncouragedResponse = response.tick();
                speaker.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, ember.getEyePos());
                speaker.swingHand(Hand.MAIN_HAND);
                ServerPlayNetworking.send(ember, new ComfortPulse());
                String detail = switch (response.kind()) {
                    case "approach" -> " after she walked closer";
                    case "held attention" -> " after she looked steadily at the object";
                    case "received object" -> " after she took the offered object";
                    default -> "";
                };
                event(world, speaker, "care", "Gave Ember a reassuring touch" + detail + ".");
                return;
            }
        }
    }

    private void observeOutingApproach(ServerWorld world, HearthResident mara, ServerPlayerEntity ember, Journey journey) {
        if (!journey.waiting() || !mara.getNavigation().isIdle() || !canHear(mara, ember) || ember.hasVehicle()) {
            journey.lastFootstep = null;
            journey.approach = 0;
            return;
        }
        Vec3d previous = journey.lastFootstep;
        Vec3d current = ember.getPos();
        journey.lastFootstep = current;
        if (previous == null || previous.squaredDistanceTo(current) > 12.25) {
            journey.approach = 0;
            return;
        }
        Vec3d anchor = mara.getPos();
        double before = previous.subtract(anchor).horizontalLength();
        double after = current.subtract(anchor).horizontalLength();
        journey.approach = Math.max(0, journey.approach + before - after);
        if (journey.approach < 0.7) return;
        journey.approach = 0;
        keep(new Event(world.getTime(), "Ember", "approach", "Came closer to Mara on foot during their outing.",
            position(ember.getEyePos()), new String[]{"Mara"}, null, null));
        if (world.getTime() <= journey.welcomesStepsUntil && withinFeedingReach(mara, ember)) {
            journey.welcomesStepsUntil = -1;
            encourage(world, mara, ember);
        }
    }

    private static boolean faces(ServerPlayerEntity ember, Vec3d item) {
        Vec3d direction = item.subtract(ember.getEyePos()).normalize();
        return ember.getRotationVec(1).dotProduct(direction) >= 0.965;
    }

    private void observeSharedAttention(ServerWorld world, ServerPlayerEntity ember) {
        if (sharedAttention == null) return;
        var moment = sharedAttention;
        if (ember == null || world.getTime() > moment.until() || moment.item().isRemoved()) {
            sharedAttention = null;
            return;
        }
        HearthResident mara = residents(world).get("Mara");
        if (mara == null || !canHear(mara, ember) || !ember.canSee(moment.item()) || !unobstructedView(ember)) return;
        boolean facing = faces(ember, moment.item().getPos());
        boolean closer = ember.getVehicle() == null && ember.distanceTo(moment.item()) <= moment.distance() - 0.7;
        if (!facing || (moment.alreadyFacing() && !closer)) return;
        String name = moment.item().getItemStack().getName().getString();
        keep(new Event(world.getTime(), "Ember", "attention", (closer ? "Moved toward " : "Turned to look at ") + name + ".",
            position(ember.getEyePos()), new String[]{"Mara"}, null, null));
        if (world.getTime() <= maraWelcomesUntil) encourage(world, mara, ember);
        sharedAttention = null;
    }

    private static boolean canHear(HearthResident person, ServerPlayerEntity listener) {
        return listener != null && person.squaredDistanceTo(listener) <= 49 && person.canSee(listener);
    }

    private static boolean unobstructedView(ServerPlayerEntity viewer) {
        return viewer.currentScreenHandler == viewer.playerScreenHandler;
    }

    private static boolean canSeeEmber(HearthResident resident, ServerPlayerEntity ember) {
        return ember != null && ember.isAlive() && resident.squaredDistanceTo(ember) <= 196 && resident.canSee(ember);
    }

    private void rememberEmber(ServerPlayerEntity ember, long tick) {
        if (tick == maraLastSightTick) return;
        Vec3d sighting = ember.getPos();
        if (maraLastSawEmber == null || tick - maraLastSightTick > 30 || ember.hasVehicle()) {
            maraLastSawHeading = Vec3d.ZERO;
        } else {
            Vec3d change = sighting.subtract(maraLastSawEmber).multiply(1, 0, 1);
            if (change.lengthSquared() >= 0.0225) maraLastSawHeading = change.normalize();
        }
        maraLastSawEmber = sighting;
        maraLastSightTick = tick;
        maraSearchStep = 0;
    }

    private void followEmber(ServerWorld world, ServerPlayerEntity ember) {
        HearthResident mara = residents(world).get("Mara");
        if (mara == null || mara.isUsingItem() || (ember != null && ember.getVehicle() == mara)) return;
        boolean visible = canSeeEmber(mara, ember);
        if (visible) rememberEmber(ember, world.getTime());
        Vec3d seen = maraLastSawEmber;
        if (seen == null) return;
        var route = mara.getNavigation();
        double distance = mara.squaredDistanceTo(seen);
        if (!visible && (distance < 9 || (maraSearchStep > 0 && distance <= 35 * 35))) {
            if (!route.isIdle()) return;
            for (int attempt = 0; attempt < 4; attempt++) {
                int step = maraSearchStep++ % 32;
                boolean sawMotion = maraLastSawHeading.lengthSquared() > 0;
                int spoke = sawMotion ? step / 4 : step % 8;
                int radius = 8 * (1 + (sawMotion ? step % 4 : step / 8));
                int turn = (spoke + 1) / 2 * (spoke % 2 == 0 ? -1 : 1);
                Vec3d heading = sawMotion ? maraLastSawHeading : new Vec3d(1, 0, 0);
                Vec3d offset = heading.rotateY((float)(turn * Math.PI / 4)).multiply(radius);
                var candidate = BlockPos.ofFloored(seen.add(offset));
                var path = route.findPathTo(candidate, 1);
                if (path != null && path.reachesTarget() && route.startMovingAlong(path, 0.72)) return;
            }
            return;
        }
        if (distance <= 5.5) {
            route.stop();
            maraSearchTarget = null;
        } else if (route.isIdle() || maraSearchTarget == null || seen.squaredDistanceTo(maraSearchTarget) > 2) {
            if (approachPosition(mara, seen, 0.78)
                    || startPartialLeg(mara, BlockPos.ofFloored(seen), 0.78)) {
                maraSearchTarget = seen;
            } else if (!visible && route.isIdle()) {
                maraSearchingUntil = 0;
                event(world, mara, "walk", "Route unavailable to Ember's last known location");
            }
        }
    }

    private static boolean approachPosition(HearthResident actor, Vec3d seen, double speed) {
        BlockPos center = BlockPos.ofFloored(seen);
        var nearby = java.util.stream.Stream.concat(java.util.stream.Stream.of(center),
            Direction.Type.HORIZONTAL.stream().map(center::offset));
        var route = actor.getNavigation();
        var path = route.findPathToAny(nearby, 0);
        return path != null && path.reachesTarget() && route.startMovingAlong(path, speed);
    }

    private void beginMeal(ServerWorld world, HearthResident actor, String recipient, Vec3d lastSawRecipient) {
        beginMeal(world, actor, recipient, lastSawRecipient, false);
    }

    private void beginMeal(ServerWorld world, HearthResident actor, String recipient, Vec3d lastSawRecipient, boolean keepForOffering) {
        String name = actor.getName().getString();
        if (errands.containsKey(name)) return;
        boolean dismounted = stepOutOfBoat(world, actor);
        if (recipient != null) journeys.remove(name);
        actor.getNavigation().stop();
        var options = new java.util.ArrayList<Pantry>();
        boolean stock = MARKET_COUNTER.equals(recipient);
        var sites = stock ? java.util.List.of("Market", "Orchard", "Garden", "Bakery") : mealPlaces;
        for (String site : sites) {
            Place place = places.get(site);
            if (place == null) continue;
            for (int[] cupboard : place.containers()) {
                options.add(new Pantry(site, new BlockPos(cupboard[0], cupboard[1], cupboard[2])));
            }
        }
        options.sort(Comparator.comparingDouble(pantry -> actor.squaredDistanceTo(Vec3d.ofCenter(pantry.cupboard()))));
        if (name.equals("Mara")) maraSearchingUntil = 0;
        var meal = new Meal(new ArrayDeque<>(options), world.getTime() + 4200, recipient, lastSawRecipient, keepForOffering);
        if (dismounted) meal.review = world.getTime() + 20;
        errands.put(name, meal);
        event(world, actor, "care", stock ? "Went to fetch stock for the Market counter."
            : recipient == null ? "Went to get a meal." : "Went to get food for " + recipient + ".");
    }

    private void continueMeal(ServerWorld world, HearthResident actor, ServerPlayerEntity ember,
                              Map<String, HearthResident> cast, Meal errand) {
        long tick = world.getTime();
        boolean stock = MARKET_COUNTER.equals(errand.recipient);
        if (tick >= errand.ends) {
            finishMeal(world, actor, stock ? "Stopped fetching market stock." : "Stopped looking for a meal.");
            return;
        }
        boolean forEmber = "Ember".equals(errand.recipient);
        HearthResident neighbor = errand.recipient == null ? null : cast.get(errand.recipient);
        boolean seesRecipient = forEmber ? canSeeEmber(actor, ember) : neighborInView(actor, neighbor);
        if (forEmber) {
            if (seesRecipient) rememberEmber(ember, tick);
            errand.lastSawRecipient = maraLastSawEmber;
        } else if (seesRecipient) {
            errand.lastSawRecipient = neighbor.getPos();
        }
        int portion = foodSlot(actor);
        if (portion >= 0) {
            if (stock) {
                bringToMarketCounter(world, actor, portion, errand);
            } else if (errand.recipient == null) {
                useFood(world, actor, null, "eat");
                finishMeal(world, actor, null);
            } else if (forEmber && withinFeedingReach(actor, ember)) {
                if (errand.keepForOffering) {
                    String food = foodStack(actor, portion).getName().getString();
                    if (holdProp(world, actor, food)) {
                        event(world, actor, "snack ready", "Brought " + food + " to offer Ember.");
                        finishMeal(world, actor, null);
                    } else finishMeal(world, actor, "Kept " + food + " in a pocket for later.");
                } else if (ember.canConsume(false)) {
                    useFood(world, actor, ember, "feed Ember");
                    finishMeal(world, actor, null);
                } else {
                    maraLastDeclinedFood = tick;
                    finishMeal(world, actor, "Kept the offered meal for later.");
                }
            } else if (neighbor != null && neighbor.isAlive() && actor.squaredDistanceTo(neighbor) <= 6.25
                    && actor.canSee(neighbor)) {
                boolean delivered = handOverFood(world, actor, neighbor, portion);
                finishMeal(world, actor, delivered ? null : neighbor.getName().getString() + " had no room to take the food.");
            } else if (seesRecipient && neighbor != null && neighbor.isTouchingWater()
                    && setDownFoodWithinReach(world, actor, neighbor, portion)) {
                finishMeal(world, actor, null);
            } else if (tick >= errand.review) {
                errand.review = tick + 20;
                returnWithFood(world, actor, seesRecipient, errand);
            }
            return;
        }
        if (errand.goingTo != null && withinCupboardReach(world, actor, errand.goingTo.cupboard())) {
            if (takeFood(world, actor, errand.goingTo.cupboard(), errand.goingTo.place())) {
                errand.review = tick;
                return;
            }
            errand.goingTo = null;
        }
        if (tick < errand.review) return;
        if (!stock && takeFoodWithinReach(world, actor)) return;
        if (bodies.get(actor.getName().getString()).nourishment <= 0) {
            for (Pantry pantry : errand.options) {
                if (withinCupboardReach(world, actor, pantry.cupboard())
                        && takeFood(world, actor, pantry.cupboard(), pantry.place())) return;
            }
            finishMeal(world, actor, "Could not find food in the reachable pantries.");
            return;
        }
        if (errand.goingTo != null && !actor.getNavigation().isIdle()) return;
        if (errand.goingTo != null) {
            double remaining = actor.getPos().squaredDistanceTo(Vec3d.ofCenter(errand.goingTo.cupboard()));
            if (remaining + 4 < errand.pantryDistance) errand.options.addFirst(errand.goingTo);
            errand.goingTo = null;
        }
        errand.review = tick + 20;
        var navigation = actor.getNavigation();
        while (!errand.options.isEmpty()) {
            Pantry pantry = errand.options.removeFirst();
            if (withinCupboardReach(world, actor, pantry.cupboard())) {
                if (takeFood(world, actor, pantry.cupboard(), pantry.place())) return;
                continue;
            }
            var path = navigation.findPathToAny(Direction.Type.HORIZONTAL.stream().map(pantry.cupboard()::offset), 0);
            Place site = places.get(pantry.place());
            boolean direct = path != null && path.reachesTarget() && navigation.startMovingAlong(path, 0.75);
            if (direct || (site != null && !inside(actor, site) && startLeg(actor, site, 0.75))) {
                errand.goingTo = pantry;
                errand.pantryDistance = actor.getPos().squaredDistanceTo(Vec3d.ofCenter(pantry.cupboard()));
                event(world, actor, "care", (stock ? "Looked for market stock at " : "Looked for food at ") + pantry.place() + ".");
                return;
            }
        }
        finishMeal(world, actor, "Could not find food in the reachable pantries.");
    }

    private void bringToMarketCounter(ServerWorld world, HearthResident actor, int portion, Meal errand) {
        var open = openMarketSlot(world, actor);
        if (open != null) {
            ItemStack item = removeFood(actor, portion);
            open.setItemStack(item);
            actor.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, open.getPos());
            actor.swingHand(Hand.MAIN_HAND);
            event(world, actor, "counter item", "Put " + item.getName().getString() + " on the counter.");
            finishMeal(world, actor, null);
            return;
        }
        long tick = world.getTime();
        if (tick < errand.review || !actor.getNavigation().isIdle()) return;
        errand.review = tick + 20;
        Place counter = places.get(MARKET_COUNTER);
        if (counter == null) {
            finishMeal(world, actor, "Could not find the Market counter.");
            return;
        }
        int[] door = counter.door();
        var entrance = new BlockPos(door[0], door[1], door[2]);
        if (actor.squaredDistanceTo(Vec3d.ofBottomCenter(entrance)) > 36) {
            if (!startLeg(actor, counter, 0.68)) finishMeal(world, actor, "Route unavailable to " + MARKET_COUNTER);
            return;
        }
        var slots = marketSlots(world).stream().filter(slot -> slot.getItemStack().isEmpty())
            .sorted(Comparator.comparingDouble(actor::squaredDistanceTo)).toList();
        for (var slot : slots) {
            if (approachPosition(actor, slot.getPos(), 0.55)) return;
        }
        finishMeal(world, actor, "Could not reach an open slot on the Market counter.");
    }

    private void returnWithFood(ServerWorld world, HearthResident actor, boolean seesRecipient, Meal errand) {
        Vec3d remembered = errand.lastSawRecipient;
        if (remembered == null) return;
        var navigation = actor.getNavigation();
        if (!seesRecipient && actor.squaredDistanceTo(remembered) < 9) {
            if (!navigation.isIdle()) return;
            for (int i = 0; i < 4; i++) {
                Direction direction = Direction.fromHorizontal((errand.search++) % 4);
                BlockPos step = BlockPos.ofFloored(remembered).offset(direction, 4);
                var nearby = navigation.findPathTo(step, 1);
                if (nearby != null && nearby.reachesTarget() && navigation.startMovingAlong(nearby, 0.75)) return;
            }
        }
        if (navigation.isIdle() || errand.following == null || errand.following.squaredDistanceTo(remembered) > 1) {
            if (!approachPosition(actor, remembered, 0.8)) {
                BlockPos target = BlockPos.ofFloored(remembered);
                var dryApproaches = BlockPos.stream(target.add(-3, 0, -3), target.add(3, 2, 3))
                    .filter(step -> Vec3d.ofBottomCenter(step).squaredDistanceTo(remembered) <= 9.61
                        && world.getBlockState(step.down()).isSideSolidFullSquare(world, step.down(), Direction.UP)
                        && world.getBlockState(step).getCollisionShape(world, step).isEmpty()
                        && world.getFluidState(step).isEmpty()
                        && world.getBlockState(step.up()).getCollisionShape(world, step.up()).isEmpty())
                    .map(BlockPos::toImmutable);
                var path = navigation.findPathToAny(dryApproaches, 0);
                if (path != null && path.reachesTarget()) {
                    navigation.startMovingAlong(path, 0.75);
                } else {
                    startPartialLeg(actor, target, 0.75);
                }
            }
            errand.following = remembered;
        }
    }

    private static boolean neighborInView(HearthResident actor, HearthResident other) {
        return other != null && other != actor && other.isAlive() && actor.squaredDistanceTo(other) <= 49 && actor.canSee(other);
    }

    private static boolean remembers(Sighting seen, long now) {
        return seen != null && now >= seen.tick();
    }

    private static boolean withinFeedingReach(HearthResident mara, ServerPlayerEntity ember) {
        return ember != null && (ember.getVehicle() == mara || (mara.squaredDistanceTo(ember) <= 6.25 && mara.canSee(ember)));
    }

    private boolean pickUpEmber(ServerWorld world, HearthResident mara, ServerPlayerEntity ember) {
        if (ember == null || !ember.isAlive()) return false;
        if (ember.getVehicle() == mara) return true;
        if (ember.hasVehicle() || !withinFeedingReach(mara, ember) || !ember.startRiding(mara, true)) return false;
        ember.setSneaking(false);
        event(world, mara, "carry", "Mara picked Ember up.");
        return true;
    }

    private void finishMeal(ServerWorld world, HearthResident actor, String notice) {
        actor.getNavigation().stop();
        errands.remove(actor.getName().getString());
        if (notice != null) event(world, actor, "care", notice);
    }

    private boolean stepOutOfBoat(ServerWorld world, HearthResident resident) {
        var body = bodies.get(resident.getName().getString());
        if (!(resident.getVehicle() instanceof BoatEntity boat) || (body != null && body.nourishment <= 0)) return false;
        String name = boat.getName().getString();
        resident.stopRiding();
        event(world, resident, "walk", "Stepped out of " + name + " to continue on foot.");
        var meal = errands.get(resident.getName().getString());
        if (meal != null) meal.review = world.getTime() + 20;
        return true;
    }

    private void tickBodies(MinecraftServer server) throws IOException {
        ServerWorld world = server.getOverworld();
        long tick = world.getTime();
        long elapsed = lastBodyTick < 0 ? 0 : Math.min(40, Math.max(0, tick - lastBodyTick));
        lastBodyTick = tick;
        boolean winter = (tick / DAY) % 336 >= 252;
        for (var entry : residents(world).entrySet()) {
            HearthResident resident = entry.getValue();
            Physiology felt = bodies.computeIfAbsent(entry.getKey(), unused -> new Physiology());
            if (elapsed > 0) {
                double speed = resident.getVelocity().horizontalLength();
                double cold = resident.isTouchingWater() ? 0.66 :
                    winter && world.isSkyVisible(resident.getBlockPos()) ? 0.42 : 0.0;
                felt.chill += 0.08 * (cold - felt.chill);
                felt.exertion += 0.10 * (Math.min(speed * 4.0, 1.0) - felt.exertion);
                double pain = resident.horizontalCollision ? 0.18 : 0.0;
                felt.soreness += 0.12 * (pain - felt.soreness);
                felt.nourishment = Math.max(0.0, felt.nourishment - elapsed * (0.0015 + 0.009 * speed + 0.002 * felt.chill));
            }
            mobility(resident, felt.nourishment > 0);
            resident.setCanPaddle(felt.nourishment > 0);
            String name = entry.getKey();
            if (errands.containsKey(name) || journeys.containsKey(name) || !resident.getNavigation().isIdle()
                    || (name.equals("Mara") && tick < maraSearchingUntil)) stepOutOfBoat(world, resident);
        }
        ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
        if (ember != null) mobility(ember, ember.getHungerManager().getFoodLevel() > 0);
        if (tick % 100 < elapsed) {
            save(home.resolve("bodies.json"), JSON.toJson(bodies));
            save(home.resolve("neighbor-memory.json"), JSON.toJson(neighbors));
            if (maraLastSawEmber != null) save(home.resolve("mara-last-saw-ember.json"), JSON.toJson(position(maraLastSawEmber)));
            if (maraLastFedEmber >= 0) save(home.resolve("mara-last-fed-ember.txt"), Long.toString(maraLastFedEmber));
            if (maraLastSawEmberEat >= 0) save(home.resolve("mara-last-saw-ember-eat.txt"), Long.toString(maraLastSawEmberEat));
            if (maraLastDeclinedFood >= 0) save(home.resolve("mara-last-declined-food.txt"), Long.toString(maraLastDeclinedFood));
        }
    }

    private static void mobility(LivingEntity person, boolean hasReserve) {
        for (var attribute : java.util.List.of(EntityAttributes.GENERIC_MOVEMENT_SPEED, EntityAttributes.GENERIC_JUMP_STRENGTH)) {
            var value = person.getAttributeInstance(attribute);
            if (value == null) continue;
            if (hasReserve) value.removeModifier(EMPTY_RESERVE);
            else if (!value.hasModifier(EMPTY_RESERVE)) {
                value.addTemporaryModifier(new EntityAttributeModifier(EMPTY_RESERVE, -1,
                    EntityAttributeModifier.Operation.ADD_MULTIPLIED_TOTAL));
            }
        }
    }

    private void setClock(MinecraftServer server, Clock command) {
        switch (command.operation()) {
            case "pause" -> server.getTickManager().setFrozen(true);
            case "play" -> server.getTickManager().setFrozen(false);
            case "step" -> {
                server.getTickManager().setFrozen(true);
                server.getTickManager().step(1);
            }
            case "rate" -> server.getTickManager().setTickRate(Math.max(1, Math.min(80, command.rate())));
            default -> { }
        }
    }

    private Map<String, HearthResident> residents(ServerWorld world) {
        Map<String, HearthResident> found = new LinkedHashMap<>();
        int verge = atlas.has("verge") ? atlas.get("verge").getAsInt() + 2 : 18;
        Box town = new Box(-verge, 25, -verge, atlas.get("width").getAsInt() + verge, 110,
                           atlas.get("depth").getAsInt() + verge);
        for (HearthResident villager : world.getEntitiesByClass(HearthResident.class, town,
                entity -> entity.getCommandTags().contains("hearth_resident"))) {
            found.put(villager.getName().getString(), villager);
        }
        return found;
    }

    private boolean apply(MinecraftServer server, Order order) {
        if (atlas == null || order == null || order.resident() == null) return false;
        ServerWorld world = server.getOverworld();
        var cast = residents(world);
        HearthResident resident = cast.get(order.resident());
        if (resident == null) return false;
        if (order.reply_to() != null) {
            if (order.resident().equals("Mara")) queueMaraReply(world, order);
            return true;
        }
        if (resident.isUsingItem()) return true;
        deferredSpeech.remove(order.resident());
        Dialogue activeTurn = dialogues.get(order.resident());
        if (activeTurn != null && activeTurn.label() != null && activeTurn.leaveAfter() == 0) return true;
        Place place = places.get(order.visit());
        Goal previous = goals.get(order.resident());
        String destination = place != null ? place.name() : previous == null ? "" : previous.destination();
        String spoken = shortText(order.say(), 105);
        boolean addressed = "Ember".equals(order.address()) && !spoken.isEmpty();
        ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
        boolean mara = order.resident().equals("Mara");
        boolean stopOuting = mara && "stop".equals(order.outing());
        Journey outing = journeys.get(order.resident());
        Dialogue planned = dialogues.get(order.resident());
        if (stopOuting && planned != null && planned.withEmber() && planned.next() != null) {
            dialogues.remove(order.resident());
        }
        if (stopOuting && outing != null && outing.withEmber) {
            journeys.remove(order.resident());
            resident.getNavigation().stop();
            event(world, resident, "walk", "Ended the outing to " + outing.destination.name() + ".");
        }
        boolean withEmber = mara && !stopOuting && ("together".equals(order.outing())
            || (outing != null && outing.withEmber && outing.destination == place)
            || (ember != null && ember.getVehicle() == resident) || "pick up".equals(order.carry()));
        if (mara && "get Ember a meal".equals(order.food())) beginMeal(world, resident, "Ember", maraLastSawEmber);
        if (mara && "bring Ember a snack".equals(order.food())) beginMeal(world, resident, "Ember", maraLastSawEmber, true);
        if (order.resident().equals("Iona") && "stock counter".equals(order.food())) {
            beginMeal(world, resident, MARKET_COUNTER, null);
        }
        if ("get a meal".equals(order.food())) beginMeal(world, resident, null, null);
        String delivery = "bring food to ";
        if (order.food() != null && order.food().startsWith(delivery)) {
            String recipient = order.food().substring(delivery.length());
            HearthResident other = cast.get(recipient);
            if (neighborInView(resident, other)) {
                beginMeal(world, resident, recipient, other.getPos());
            } else if (other != null && other != resident) {
                Sighting seen = neighbors.getOrDefault(order.resident(), Map.of()).get(recipient);
                if (remembers(seen, world.getTime())) beginMeal(world, resident, recipient,
                    new Vec3d(seen.at()[0], seen.at()[1], seen.at()[2]));
            }
        }
        if (errands.containsKey(order.resident()) && "stop meal errand".equals(order.food())) {
            finishMeal(world, resident, "Stopped the meal errand.");
        }
        boolean onErrand = errands.containsKey(order.resident());
        if (onErrand) place = null;
        var offer = propOffers.get(order.resident());
        if (offer != null && !offer.received() && (onErrand || order.seek() || place != null
                || !shortText(order.carry(), 20).isEmpty() || !shortText(order.food(), 40).isEmpty()
                || (!shortText(order.prop(), 65).isEmpty() && !offer.name().equals(order.prop())))) {
            propOffers.remove(order.resident());
            resident.lowerHand();
        }
        long now = world.getTime();
        boolean wasSeeking = mara && now < maraSearchingUntil && !withinFeedingReach(resident, ember);
        boolean seeking = mara && !onErrand && (order.seek() || (place == null && wasSeeking)
            || (addressed && !canHear(resident, ember) && (outing == null || !outing.withEmber || stopOuting)))
            && (canSeeEmber(resident, ember) || maraLastSawEmber != null) && (ember == null || ember.getVehicle() != resident);
        if (mara) {
            if (!seeking || !wasSeeking) {
                maraSearchTarget = null;
            }
            maraSearchingUntil = seeking ? now + 440 : 0;
        }
        if (seeking) {
            if (outing != null && outing.withEmber && !stopOuting && (place == null || place == outing.destination)) {
                if (!outing.waiting()) outing.waitingSince = now;
            } else {
                journeys.remove(order.resident());
            }
            followEmber(world, ember);
            if (!wasSeeking && !withinFeedingReach(resident, ember)) {
                event(world, resident, "walk", canSeeEmber(resident, ember)
                    ? "Walked toward Ember." : "Looking for Ember where she was last seen.");
            }
            if (order.seek()) place = null;
        }
        if (!mara && order.seek() && !onErrand && canSeeEmber(resident, ember)) {
            if (approachPosition(resident, ember.getPos(), 0.55)) {
                journeys.remove(order.resident());
                event(world, resident, "walk", "Walked closer to greet Ember.");
                place = null;
            }
        }
        goals.put(order.resident(), new Goal(shortText(order.goal(), 100), destination));
        boolean wantsPickup = mara && !onErrand && "pick up".equals(order.carry());
        boolean pickedUp = wantsPickup && pickUpEmber(world, resident, ember);
        if (mara && "set down".equals(order.carry()) && ember != null && ember.getVehicle() == resident) {
            ember.stopRiding();
            event(world, resident, "carry", "Mara set Ember down.");
        }
        if (wantsPickup && !pickedUp && withEmber && place != null) {
            if (ember != null && !ember.hasVehicle() && (canSeeEmber(resident, ember) || maraLastSawEmber != null)) {
                Journey pickup = new Journey(place, true);
                pickup.pickingUpUntil = now + 180;
                journeys.put(order.resident(), pickup);
                maraSearchingUntil = pickup.pickingUpUntil;
                seeking = true;
                followEmber(world, ember);
                event(world, resident, "carry", "Moved closer to pick Ember up for " + place.name() + ".");
            } else {
                event(world, resident, "carry", "Could not pick Ember up to go to " + place.name() + ".");
            }
            place = null;
        }
        if (!seeking && place != null && !addressed) walk(world, resident, place, withEmber);
        if (!onErrand) useFood(world, resident, ember, order.food());
        String prop = resident.isUsingItem() ? "" : shortText(order.prop(), 65);
        String handReference = shortText(order.reference_hand(), 65);
        String otherDisplay = shortText(order.compare_with(), 65);
        String displayName = shortText(order.show_display(), 65);
        String referent = shortText(order.lookAt(), 65);
        Place table = servingView(referent);
        if (table != null && addressed) {
            if (onErrand || !prop.isEmpty() || !handReference.isEmpty() || !otherDisplay.isEmpty()
                    || !displayName.isEmpty() || !counterVisible(world, resident, servingSlots(world, table))) {
                event(world, resident, "servings missed", table.name());
                return true;
            }
            place = null;
        }
        ReadingLabel label = null;
        if (referent.startsWith(LABEL_PREFIX)) {
            if (addressed && !onErrand && prop.isEmpty() && handReference.isEmpty() && otherDisplay.isEmpty()
                    && displayName.isEmpty() && order.audio() != null && !order.audio().isBlank()) {
                label = servingLabels(world, resident).get(referent);
            }
            if (label == null || !words(spoken).equals(words(label.text()))) {
                event(world, resident, "label missed", referent);
                return true;
            }
            place = null;
        }
        DisplayEntity.ItemDisplayEntity display = null;
        if (!displayName.isEmpty()) {
            if (addressed && !onErrand && prop.isEmpty() && handReference.isEmpty() && otherDisplay.isEmpty()) {
                var viewer = canSeeEmber(resident, ember) ? ember : resident;
                display = exhibits(world, resident).stream()
                    .filter(item -> item.getItemStack().getName().getString().equals(displayName))
                    .filter(item -> viewer != ember || showableDisplay(world, resident, ember, item))
                    .min(Comparator.comparingDouble(viewer::squaredDistanceTo)).orElse(null);
            }
            if (display == null) {
                event(world, resident, "show missed", "The display of " + displayName + " was unavailable.");
                return true;
            }
            place = null;
        }
        DisplayPair comparison = null;
        if (!otherDisplay.isEmpty()) {
            if (addressed && !onErrand && prop.isEmpty() && handReference.isEmpty()) {
                comparison = findComparison(world, resident, ember, shortText(order.lookAt(), 65), otherDisplay,
                                            !shortText(order.ask_for(), 65).isEmpty());
            }
            if (comparison == null) {
                event(world, resident, "comparison missed", "Two display objects were unavailable.");
                return true;
            }
            place = null;
        }
        boolean neighborOffer = referent.startsWith(OFFERED_BY);
        String visibleHand = handReference.isEmpty() ? "" : neighborOffer
            ? visibleSharedOffer(world, resident, cast.get(referent.substring(OFFERED_BY.length())), ember)
            : visibleEmberHand(world, resident, ember);
        if (!handReference.isEmpty() && (!addressed || !prop.isEmpty() || !handReference.equals(visibleHand))) {
            event(world, resident, "hand reference missed", handReference);
            return true;
        }
        Dialogue previousTurn = dialogues.get(order.resident());
        if (previousTurn != null && previousTurn.leaveAfter() == 0 && previousTurn.prop() != null
                && !onErrand && comparison == null && handReference.isEmpty() && display == null
                && (prop.isEmpty() || previousTurn.prop().equals(prop))) return true;
        if (previousTurn != null && previousTurn.display() != null) {
            if (!onErrand && place == null && prop.isEmpty() && comparison == null && handReference.isEmpty()
                    && label == null && (display == null || display == previousTurn.display()) && !order.seek()) return true;
            event(world, resident, "show missed", "Set aside the display presentation.");
        }
        if (previousTurn != null && previousTurn.comparison() != null && !onErrand && place == null
                && prop.isEmpty() && handReference.isEmpty() && display == null
                && label == null && (comparison == null || comparison.equals(previousTurn.comparison()))) return true;
        if (previousTurn != null) finishViewGuide(world, resident, ember, previousTurn.preparation(), true);
        if (previousTurn != null && previousTurn.leaveAfter() == 0 && previousTurn.prop() != null) {
            event(world, resident, "show missed", "Set aside the presentation of " + previousTurn.prop() + ".");
            dialogues.remove(order.resident());
        }
        Journey trip = journeys.get(order.resident());
        if (!onErrand && prop.equals("put down")) {
            putDown(world, resident);
            prop = "";
        } else if (!onErrand && prop.equals("put on market counter")) {
            var open = openMarketSlot(world, resident);
            if (open == null || !placeDisplayItem(resident, open)) return true;
            event(world, resident, "counter item", "Put " + open.getItemStack().getName().getString() + " on the counter.");
            prop = "";
        } else if (!onErrand && prop.equals("put on serving tray")) {
            var open = openServingSlot(world, resident);
            if (open == null || !placeDisplayItem(resident, open)) return true;
            Place surface = servingPlaces.values().stream().filter(site -> inside(open.getX(), open.getZ(), site))
                .findFirst().orElse(null);
            resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, open.getPos());
            resident.swingHand(Hand.MAIN_HAND);
            event(world, resident, "tray item", "Put " + itemName(open) + " on "
                + (surface == null ? "a serving tray" : "a tray at " + surface.name()) + ".");
            prop = "";
        } else if (!onErrand && !addressed && !prop.isEmpty() && trip != null && place == trip.destination
                && ("Home cupboard".equals(place.name()) || "Square cupboard".equals(place.name()))) {
            dialogues.remove(order.resident());
            trip.cupboardPickup = prop;
        } else if (!prop.isEmpty() && (onErrand || (!addressed && !holdProp(world, resident, prop)))) {
            event(world, resident, "show missed", "Could not pick up " + prop + ".");
            return true;
        }
        if (!addressed) point(world, resident, order.lookAt(), null);
        String posted = shortText(order.note(), 57);
        if (!posted.isEmpty() && !MARKET_TALLY.equals(order.lookAt())) postNote(world, resident, posted);
        if (order.tally_item() != null && !order.tally_item().isBlank()) {
            postTally(world, resident, order.tally_item(), order.tally_count());
        }
        if (addressed) {
            boolean offerProp = order.offer_prop() && !prop.isEmpty() && !onErrand;
            if (offerProp) place = null;
            boolean visualTurn = comparison != null || marketView(referent) || table != null
                || display != null || !prop.isEmpty() || label != null;
            if (pickedUp && withEmber && place != null && !seeking && !onErrand && !visualTurn && handReference.isEmpty()) {
                walk(world, resident, place, true);
                place = null;
            }
            String invitation = shortText(order.comparison_invitation(), 45);
            String requested = referenceTarget(comparison, shortText(order.ask_for(), 65), spoken, order.audio(), invitation);
            String reply = shortText(order.received_say(), 65);
            VoiceLine receivedReply = offerProp && !reply.isEmpty() && order.received_audio() != null
                    && !order.received_audio().isBlank()
                ? new VoiceLine(reply, order.received_audio(), speechDuration(order.received_ticks())) : null;
            ViewPreparation preparation = visualTurn
                ? new ViewPreparation(mara && order.guide_comparison(), invitation,
                    order.invitation_audio(), speechDuration(order.invitation_ticks()), requested, receivedReply,
                    order.observed_servings(), order.prior_servings()) : null;
            dialogues.put(order.resident(), new Dialogue(spoken, place,
                now + (prop.isEmpty() && display == null && label == null ? 500 : PROP_PRESENTATION_TICKS), 0,
                order.lookAt(), order.encourage(), order.welcome(), order.audio(), prop.isEmpty() ? null : prop,
                handReference.isEmpty() ? null : handReference, comparison, speechDuration(order.speech_ticks()),
                preparation, display, withEmber, offerProp, label));
            if (comparison != null) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES,
                    comparison.first().getPos().lerp(comparison.second().getPos(), 0.5));
                resident.swingHand(Hand.MAIN_HAND);
            }
            if (display != null) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, display.getPos());
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", displayName);
            }
            if (label != null) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, Vec3d.ofCenter(label.pos()));
                resident.swingHand(Hand.MAIN_HAND);
            }
            if (marketView(order.lookAt())) point(world, resident, order.lookAt(), null);
            if (!seeking && !onErrand && canHear(resident, ember)) {
                if (comparison != null || display != null || label != null || table != null || !prop.isEmpty() || !handReference.isEmpty()
                        || !journeys.containsKey(order.resident())) {
                    resident.getNavigation().stop();
                }
            } else if (!seeking && !onErrand && !journeys.containsKey(order.resident())) {
                var recalled = events.descendingIterator();
                while (recalled.hasNext()) {
                    Event memory = recalled.next();
                    if (memory.who().equals("Ember") && java.util.Arrays.asList(memory.audience()).contains(order.resident())) {
                        double[] spot = memory.origin();
                        resident.getNavigation().startMovingTo(spot[0],spot[1],spot[2],0.68);
                        break;
                    }
                }
            }
        } else if (!spoken.isEmpty() && !isSpeaking(order.resident(), now)) {
            var reply = new VoiceLine(spoken, order.audio(), speechDuration(order.speech_ticks()));
            if (canTakeSpeechTurn(resident, ember, now)) speakAside(world, resident, reply);
            else deferredSpeech.put(order.resident(), new DeferredSpeech(reply, now + 100));
        }
        return true;
    }

    private static String heldName(LivingEntity holder) {
        ItemStack stack = holder.getMainHandStack();
        return stack.isEmpty() ? "" : stack.getName().getString();
    }

    private boolean holdProp(ServerWorld world, HearthResident resident, String name) {
        if (heldName(resident).equals(name)) return true;
        var pockets = resident.getInventory();
        for (int slot = 0; slot < pockets.size(); slot++) {
            ItemStack kept = pockets.getStack(slot);
            if (kept.isEmpty() || !kept.getName().getString().equals(name)) continue;
            pockets.setStack(slot, resident.getMainHandStack());
            resident.equipStack(EquipmentSlot.MAINHAND, kept);
            event(world, resident, "took from pocket", name);
            return true;
        }
        for (var display : exhibits(world, resident)) {
            ItemStack stack = display.getItemStack();
            if (display.getCommandTags().contains(FIXED_DISPLAY)
                    || resident.squaredDistanceTo(display) > 10.24 || !stack.getName().getString().equals(name)) continue;
            if (!clearHand(resident)) return false;
            display.setItemStack(ItemStack.EMPTY);
            resident.equipStack(EquipmentSlot.MAINHAND, stack);
            event(world, resident, "picked up", name);
            return true;
        }
        for (ItemEntity item : floorProps(world, resident)) {
            if (!item.getStack().getName().getString().equals(name)) continue;
            if (!clearHand(resident)) return false;
            resident.equipStack(EquipmentSlot.MAINHAND, item.getStack().copy());
            item.discard();
            event(world, resident, "picked up", name);
            return true;
        }
        for (BarrelBlockEntity cupboard : reachableCupboards(world, resident)) {
            for (int slot = 0; slot < cupboard.size(); slot++) {
                ItemStack stack = cupboard.getStack(slot);
                if (stack.isEmpty() || !stack.getName().getString().equals(name)) continue;
                if (!clearHand(resident)) return false;
                resident.equipStack(EquipmentSlot.MAINHAND, cupboard.removeStack(slot, 1));
                cupboard.markDirty();
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "cupboard item", "Took " + name + " from a cupboard.");
                return true;
            }
        }
        return false;
    }

    private static boolean clearHand(HearthResident resident) {
        ItemStack old = resident.getMainHandStack();
        if (old.isEmpty()) return true;
        ItemStack left = resident.getInventory().addStack(old.copy());
        resident.equipStack(EquipmentSlot.MAINHAND, left);
        return left.isEmpty();
    }

    private static java.util.List<ItemEntity> floorProps(ServerWorld world, HearthResident resident) {
        return world.getEntitiesByClass(ItemEntity.class, resident.getBoundingBox().expand(3.2),
            item -> !item.getStack().isEmpty() && resident.squaredDistanceTo(item) <= 10.24 && resident.canSee(item));
    }

    private void putDown(ServerWorld world, HearthResident resident) {
        ItemStack held = resident.getMainHandStack();
        if (held.isEmpty()) return;
        if (resident.dropStack(held.copy()) != null) {
            resident.equipStack(EquipmentSlot.MAINHAND, ItemStack.EMPTY);
            event(world, resident, "put down", held.getName().getString());
        }
    }

    private BlockPos tallyPosition() {
        Place counter = places.get(MARKET_COUNTER);
        if (counter == null) return null;
        int[] mark = counter.notice();
        return new BlockPos(mark[0], mark[1], mark[2]);
    }

    private java.util.List<DisplayEntity.ItemDisplayEntity> marketSlots(ServerWorld world) {
        Place counter = places.get(MARKET_COUNTER);
        if (counter == null) return java.util.List.of();
        int[] bounds = counter.bounds();
        int floor = counter.door()[1];
        return world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class,
            new Box(bounds[0], floor, bounds[1], bounds[2] + 1, floor + 2, bounds[3] + 1),
            item -> item.getCommandTags().contains(COUNTER_SLOT));
    }

    private static boolean marketView(String target) {
        return MARKET_COUNTER.equals(target) || MARKET_CHECK.equals(target);
    }

    private Place servingView(String target) {
        return target != null && target.startsWith(SERVINGS_PREFIX)
            ? servingPlaces.get(target.substring(SERVINGS_PREFIX.length())) : null;
    }

    private java.util.List<DisplayEntity.ItemDisplayEntity> servingSlots(ServerWorld world, Place table) {
        int[] bounds = table.bounds();
        int floor = table.door()[1];
        var slots = world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class,
            new Box(bounds[0], floor, bounds[1], bounds[2] + 1, floor + 2, bounds[3] + 1),
            item -> item.getCommandTags().contains(SERVING_SLOT)).stream()
            .sorted(Comparator.comparingDouble(slot -> slot.getX())).toList();
        return slots.size() == table.original_stock().length ? slots : java.util.List.of();
    }

    private java.util.List<Vec3d> marketTargets(ServerWorld world, String target) {
        var slots = marketSlots(world).stream().sorted(Comparator.comparingDouble(slot -> slot.getX())).toList();
        if (slots.isEmpty()) return java.util.List.of();
        var targets = new java.util.ArrayList<Vec3d>();
        for (var slot : slots) targets.add(slot.getPos());
        if (MARKET_CHECK.equals(target)) {
            BlockPos mark = tallyPosition();
            if (mark == null || !(world.getBlockEntity(mark) instanceof SignBlockEntity)) return java.util.List.of();
            targets.add(Vec3d.ofBottomCenter(mark).add(0, 0.85, 0));
        }
        return targets;
    }

    private String marketViewRecord(ServerWorld world, String target) {
        var counts = marketCounts(marketSlots(world));
        Tally tally = MARKET_CHECK.equals(target) ? readTally(world) : null;
        if (tally == null) return "Market counter with " + counts.values().stream().mapToInt(Integer::intValue).sum() + " items";
        return "Market tally and counter. " + tally.date() + " tally for " + tally.item() + " is " + tally.count()
            + ". Current count " + countForTally(tally, counts) + ".";
    }

    private DisplayEntity.ItemDisplayEntity openMarketSlot(ServerWorld world, HearthResident actor) {
        return marketSlots(world).stream().filter(slot -> slot.getItemStack().isEmpty()
                && actor.squaredDistanceTo(slot) <= 10.24 && actor.canSee(slot))
            .min(Comparator.comparingDouble(actor::squaredDistanceTo)).orElse(null);
    }

    private DisplayEntity.ItemDisplayEntity openServingSlot(ServerWorld world, HearthResident actor) {
        return world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class, actor.getBoundingBox().expand(3.2),
            slot -> slot.getCommandTags().contains(SERVING_SLOT) && slot.getItemStack().isEmpty()
                && actor.squaredDistanceTo(slot) <= 10.24 && actor.canSee(slot)).stream()
            .min(Comparator.comparingDouble(actor::squaredDistanceTo)).orElse(null);
    }

    private static boolean isServingSurface(DisplayEntity.ItemDisplayEntity slot) {
        var tags = slot.getCommandTags();
        return tags.contains(COUNTER_SLOT) || tags.contains(SERVING_SLOT);
    }

    private static boolean placeDisplayItem(LivingEntity actor, DisplayEntity.ItemDisplayEntity slot) {
        ItemStack hand = actor.getMainHandStack();
        if (hand.isEmpty() || !slot.getItemStack().isEmpty()) return false;
        slot.setItemStack(hand.split(1));
        actor.equipStack(EquipmentSlot.MAINHAND, hand.isEmpty() ? ItemStack.EMPTY : hand);
        return true;
    }

    private void useServingSlot(ServerPlayerEntity ember, DisplayEntity.ItemDisplayEntity slot) {
        boolean counter = slot.getCommandTags().contains(COUNTER_SLOT);
        String surface = counter ? "the counter" : "a serving tray";
        String action;
        ItemStack item = slot.getItemStack();
        if (ember.getMainHandStack().isEmpty() && !item.isEmpty()) {
            slot.setItemStack(ItemStack.EMPTY);
            ember.equipStack(EquipmentSlot.MAINHAND, item);
            action = "Took " + item.getName().getString() + " from " + surface + ".";
        } else if (placeDisplayItem(ember, slot)) {
            action = "Put " + slot.getItemStack().getName().getString() + " on " + surface + ".";
        } else return;
        keep(new Event(ember.getWorld().getTime(), "Ember", counter ? "counter item" : "tray item", action,
            position(ember.getEyePos()), learnerWitnesses(ember), null, null));
    }

    private void useBarrel(ServerPlayerEntity ember, BarrelBlockEntity barrel) {
        ItemStack hand = ember.getMainHandStack();
        for (int slot = 0; slot < barrel.size(); slot++) {
            ItemStack stock = barrel.getStack(slot);
            String action;
            if (hand.isEmpty() && !stock.isEmpty()) {
                ItemStack item = barrel.removeStack(slot, 1);
                ember.setStackInHand(Hand.MAIN_HAND, item);
                action = "Took " + item.getName().getString() + " from a barrel.";
            } else if (!hand.isEmpty() && stock.isEmpty()) {
                ItemStack item = hand.split(1);
                barrel.setStack(slot, item);
                if (hand.isEmpty()) ember.setStackInHand(Hand.MAIN_HAND, ItemStack.EMPTY);
                action = "Put " + item.getName().getString() + " in a barrel.";
            } else continue;
            barrel.markDirty();
            keep(new Event(ember.getWorld().getTime(), "Ember", "cupboard item", action,
                position(ember.getEyePos()), learnerWitnesses(ember), null, null));
            return;
        }
    }

    private String[] learnerWitnesses(ServerPlayerEntity ember) {
        return residents(ember.getServerWorld()).values().stream()
            .filter(person -> person.squaredDistanceTo(ember) <= 49 && person.canSee(ember))
            .map(person -> person.getName().getString()).toArray(String[]::new);
    }

    public static boolean isLearner(ServerPlayerEntity player) {
        return active != null && active.atlas != null && player.getWorld().getRegistryKey().equals(World.OVERWORLD)
            && active.learner.equalsIgnoreCase(player.getName().getString());
    }

    public static void observeGettingDown(ServerPlayerEntity player, HearthResident carrier) {
        var mod = active;
        mod.keep(new Event(player.getWorld().getTime(), "Ember", "got down",
            "Pushed down out of " + carrier.getName().getString() + "’s arms.", position(player.getEyePos()),
            mod.learnerWitnesses(player), null, null));
    }

    public static void observeEating(ServerPlayerEntity player, ItemStack food) {
        if (!isLearner(player)) return;
        var mod = active;
        var witnesses = mod.learnerWitnesses(player);
        long tick = player.getWorld().getTime();
        if (java.util.Arrays.asList(witnesses).contains("Mara")) mod.maraLastSawEmberEat = tick;
        mod.keep(new Event(tick, "Ember", "self meal", "Ate " + food.getName().getString() + ".",
            position(player.getEyePos()), witnesses, null, null));
    }

    private boolean reachForWindfall(ServerPlayerEntity ember, BlockPos surface) {
        if (!ember.getMainHandStack().isEmpty()) return false;
        var world = ember.getServerWorld();
        var withinReach = world.getEntitiesByClass(ItemEntity.class, new Box(surface.up()).expand(0.15, 0.5, 0.15),
            item -> item.getCommandTags().contains(WINDFALL) && !item.getStack().isEmpty()
                && ember.squaredDistanceTo(item) <= 6.25 && ember.canSee(item));
        var item = withinReach.stream().min(Comparator.comparingDouble(ember::squaredDistanceTo)).orElse(null);
        if (item == null) return false;
        ItemStack remaining = item.getStack().copy();
        ItemStack fruit = remaining.split(1);
        if (remaining.isEmpty()) item.discard();
        else item.setStack(remaining);
        ember.setStackInHand(Hand.MAIN_HAND, fruit);
        recordWindfall(ember, "Reached for and took " + fruit.getName().getString() + ".");
        return true;
    }

    public static void observeWindfallPickup(ServerPlayerEntity player, String fruit) {
        var mod = active;
        if (mod == null || mod.atlas == null || !player.getWorld().getRegistryKey().equals(World.OVERWORLD)
                || !mod.learner.equalsIgnoreCase(player.getName().getString())) return;
        mod.recordWindfall(player, "Picked up " + fruit + " from the ground.");
    }

    private void recordWindfall(ServerPlayerEntity player, String action) {
        keep(new Event(player.getWorld().getTime(), "Ember", "windfall pickup", action,
            position(player.getEyePos()), learnerWitnesses(player), null, null));
    }

    private static Map<String, Integer> marketCounts(java.util.List<DisplayEntity.ItemDisplayEntity> slots) {
        var counts = new java.util.TreeMap<String, Integer>();
        for (var slot : slots) {
            ItemStack item = slot.getItemStack();
            if (!item.isEmpty()) counts.merge(item.getName().getString(), item.getCount(), Integer::sum);
        }
        return counts;
    }

    private static boolean matchesServingCount(java.util.List<DisplayEntity.ItemDisplayEntity> slots, Map<String, Integer> expected) {
        var actual = marketCounts(slots);
        return expected.entrySet().stream().allMatch(entry -> actual.getOrDefault(entry.getKey(), 0).equals(entry.getValue()));
    }

    private Tally readTally(ServerWorld world) {
        BlockPos pos = tallyPosition();
        if (pos == null || !(world.getBlockEntity(pos) instanceof SignBlockEntity board)) return null;
        var writing = board.getFrontText();
        String signed = writing.getMessage(2, false).getString();
        int separator = signed.indexOf(" by ");
        if (separator < 0) return null;
        try {
            return new Tally(writing.getMessage(1, false).getString(), Integer.parseInt(signed.substring(0, separator)),
                signed.substring(separator + 4), writing.getMessage(3, false).getString());
        } catch (NumberFormatException invalid) {
            return null;
        }
    }

    private static boolean counterVisible(ServerWorld world, HearthResident resident,
                                          java.util.List<DisplayEntity.ItemDisplayEntity> slots) {
        return !slots.isEmpty() && slots.stream().allMatch(slot -> resident.squaredDistanceTo(slot) <= 36
            && resident.canSee(slot));
    }

    private static int countForTally(Tally tally, Map<String, Integer> counts) {
        return ALL_ITEMS.equalsIgnoreCase(tally.item()) ? counts.values().stream().mapToInt(Integer::intValue).sum()
            : counts.entrySet().stream().filter(item -> item.getKey().equalsIgnoreCase(tally.item()))
                .mapToInt(Map.Entry::getValue).sum();
    }

    private boolean tallyInReach(ServerWorld world, HearthResident resident) {
        BlockPos pos = tallyPosition();
        if (pos == null || !(world.getBlockEntity(pos) instanceof SignBlockEntity)) return false;
        Vec3d writing = Vec3d.ofBottomCenter(pos).add(0, 0.85, 0);
        return resident.squaredDistanceTo(writing) <= 20.25 && visibleFrom(world, resident, resident.getEyePos(), writing);
    }

    private void postTally(ServerWorld world, HearthResident resident, String item, int count) {
        var slots = marketSlots(world);
        if (!tallyInReach(world, resident) || !counterVisible(world, resident, slots) || count < 0) return;
        if (!(world.getBlockEntity(tallyPosition()) instanceof SignBlockEntity board)) return;
        String name = shortText(item, 19);
        if (name.isBlank() || count > 99) return;
        String author = resident.getName().getString();
        String date = "Day " + (world.getTime() / DAY + 1);
        var writing = board.getFrontText().withMessage(1, Text.literal(name))
            .withMessage(2, Text.literal(count + " by " + author)).withMessage(3, Text.literal(date));
        board.setText(writing, true);
        event(world, resident, "tally posted", name + ": " + count + ". " + date + ".");
    }

    private void point(ServerWorld world, HearthResident resident, String target, ServerPlayerEntity listener) {
        if (target == null || target.isBlank()) return;
        if (marketView(target) || MARKET_TALLY.equals(target)) {
            BlockPos mark = tallyPosition();
            if (mark == null) return;
            Vec3d toward = Vec3d.ofBottomCenter(mark).add(marketView(target) ? -2.5 : 0, 0.8, 0);
            if (resident.squaredDistanceTo(toward) <= 49 && visibleFrom(world, resident, resident.getEyePos(), toward)) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, toward);
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", target);
            }
            return;
        }
        Place pointing = places.get(target);
        if (pointing != null) {
            int[] marker = pointing.notice();
            Vec3d toward = new Vec3d(marker[0] + 0.5, marker[1] + 0.5, marker[2] + 0.5);
            if (resident.squaredDistanceTo(toward) <= 144) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, toward);
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", pointing.name());
            }
        } else if (!resident.getMainHandStack().isEmpty() && resident.getMainHandStack().getName().getString().equals(target)) {
            resident.swingHand(Hand.MAIN_HAND);
            event(world, resident, "point", target);
        } else {
            for (var display : exhibits(world, resident)) {
                if (!display.getItemStack().getName().getString().equals(target)) continue;
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, display.getPos());
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", target);
                if (listener != null && resident.getName().getString().equals("Mara") && listener.distanceTo(display) <= 9) {
                    sharedAttention = new SharedAttention(display, listener.distanceTo(display),
                        faces(listener, display.getPos()), world.getTime() + 100);
                }
                return;
            }
            for (var desk : readingDesks(world, resident)) {
                if (!desk.title().equals(target)) continue;
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, Vec3d.ofBottomCenter(desk.pos()).add(0, 1, 0));
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", desk.title());
                return;
            }
        }
    }

    private static java.util.List<ReadingDesk> readingDesks(ServerWorld world, HearthResident resident) {
        var nearby = new java.util.ArrayList<ReadingDesk>();
        for (BlockPos pos : BlockPos.iterateOutwards(resident.getBlockPos(), 4, 1, 4)) {
            if (!(world.getBlockEntity(pos) instanceof LecternBlockEntity desk)) continue;
            Vec3d book = Vec3d.ofBottomCenter(pos).add(0, 1, 0);
            if (resident.squaredDistanceTo(book) > 16 || !visibleFrom(world, resident, resident.getEyePos(), book)) continue;
            var contents = desk.getBook().get(DataComponentTypes.WRITTEN_BOOK_CONTENT);
            int index = desk.getCurrentPage();
            if (contents == null || index < 0 || index >= contents.pages().size()) continue;
            String page = contents.pages().get(index).raw().getString();
            nearby.add(new ReadingDesk(pos.toImmutable(), contents.title().raw(), shortText(page, 256)));
        }
        return nearby;
    }

    private Map<String, ReadingLabel> servingLabels(ServerWorld world, HearthResident resident) {
        var labels = new LinkedHashMap<String, ReadingLabel>();
        for (Place table : servingPlaces.values()) {
            int[] bounds = table.bounds();
            for (int x = bounds[0] + 1; x <= bounds[2]; x++) {
                BlockPos pos = new BlockPos(x, table.door()[1], bounds[1]);
                Vec3d center = Vec3d.ofCenter(pos);
                if (resident.squaredDistanceTo(center) > 30.25
                        || !(world.getBlockEntity(pos) instanceof SignBlockEntity board)
                        || !visibleFrom(world, resident, resident.getEyePos(), center)) continue;
                String text = signText(board, true, false);
                if (!text.isBlank() && !text.contains("\n") && text.length() <= 30
                        && text.equals(signText(board, false, false))) {
                    labels.putIfAbsent(LABEL_PREFIX + text, new ReadingLabel(pos, text));
                }
            }
        }
        return labels;
    }

    static SignBlockEntity visibleSign(World world, LivingEntity viewer, Vec3d eye) {
        int[] offsets = {0, -5, 5, -10, 10};
        for (int pitch : offsets) {
            for (int yaw : offsets) {
                Vec3d sight = Vec3d.fromPolar(viewer.getPitch() + pitch, viewer.getYaw() + yaw);
                var hit = world.raycast(new RaycastContext(eye, eye.add(sight.multiply(5.5)),
                    RaycastContext.ShapeType.OUTLINE, RaycastContext.FluidHandling.NONE, viewer));
                if (hit.getType() == HitResult.Type.BLOCK
                        && world.getBlockEntity(hit.getBlockPos()) instanceof SignBlockEntity board) return board;
            }
        }
        return null;
    }

    static String signText(SignBlockEntity board, boolean front, boolean filtered) {
        var text = front ? board.getFrontText() : board.getBackText();
        var writing = new StringBuilder();
        for (int line = 0; line < 4; line++) {
            if (line > 0) writing.append('\n');
            writing.append(text.getMessage(line, filtered).getString());
        }
        return writing.toString().stripTrailing();
    }

    private void postNote(ServerWorld world, HearthResident resident, String posted) {
        for (Place site : places.values()) {
            if (MARKET_COUNTER.equals(site.name())) continue;
            int[] mark = site.notice();
            if (resident.squaredDistanceTo(mark[0] + 0.5, mark[1], mark[2] + 0.5) <= 16 &&
                    world.getBlockEntity(new BlockPos(mark[0], mark[1], mark[2])) instanceof SignBlockEntity board) {
                var writing = board.getFrontText();
                int length = posted.codePointCount(0, posted.length());
                for (int row = 1; row < 4; row++) {
                    int start = Math.min(length, (row - 1) * 19);
                    int end = Math.min(length, row * 19);
                    int from = posted.offsetByCodePoints(0, start);
                    int to = posted.offsetByCodePoints(from, end - start);
                    writing = writing.withMessage(row, Text.literal(posted.substring(from, to)));
                }
                board.setText(writing, true);
                event(world, resident, "note", posted);
                break;
            }
        }
    }

    private void useFood(ServerWorld world, HearthResident resident, ServerPlayerEntity learner, String option) {
        if (option == null || option.isBlank()) return;
        int held = foodSlot(resident);
        if ("take food".equals(option) && held < 0) {
            if (takeFoodWithinReach(world, resident)) return;
            for (Place place : places.values()) {
                for (int[] at : place.containers()) {
                    BlockPos cupboard = new BlockPos(at[0], at[1], at[2]);
                    if (withinCupboardReach(world, resident, cupboard)
                            && takeFood(world, resident, cupboard, place.name())) return;
                }
            }
            return;
        }
        if (held < 0) return;
        ItemStack portion = foodStack(resident, held);
        FoodComponent nutrition = portion.get(DataComponentTypes.FOOD);
        if (nutrition == null) return;
        String food = portion.getName().getString();
        if ("eat".equals(option)) {
            if (held != resident.getInventory().size()) {
                resident.getInventory().setStack(held, resident.getMainHandStack());
                resident.equipStack(EquipmentSlot.MAINHAND, portion);
            }
            resident.getNavigation().stop();
            resident.lowerHand();
            resident.setCurrentHand(Hand.MAIN_HAND);
            if (resident.isUsingItem()) event(world, resident, "eating", "Started eating " + food + ".");
        } else if ("feed Ember".equals(option) && "Mara".equals(resident.getName().getString())
                && withinFeedingReach(resident, learner)) {
            if (learner.canConsume(false)) {
                learner.eatFood(world, removeFood(resident, held), nutrition);
                mobility(learner, learner.getHungerManager().getFoodLevel() > 0);
                maraLastFedEmber = world.getTime();
                event(world, resident, "feeding", "Fed Ember " + food + ".");
            } else {
                maraLastDeclinedFood = world.getTime();
                event(world, resident, "care", "Ember left the offered " + food + " untouched.");
            }
        } else if ("set food down".equals(option)) {
            resident.dropStack(removeFood(resident, held));
            event(world, resident, "food", "Set down " + food + ".");
        }
    }

    static void observeResidentEating(ServerWorld world, HearthResident resident, String food, FoodComponent nutrition) {
        if (active == null || active.atlas == null || !active.hearthBody(resident)) return;
        Physiology body = active.bodies.computeIfAbsent(resident.getName().getString(), unused -> new Physiology());
        body.nourishment = Math.min(20.0, body.nourishment + nutrition.nutrition());
        mobility(resident, body.nourishment > 0);
        active.event(world, resident, "food", "Ate " + food + ".");
    }

    private static boolean receiveFood(HearthResident recipient, ItemStack portion) {
        if (recipient.getMainHandStack().isEmpty()) {
            recipient.equipStack(EquipmentSlot.MAINHAND, portion);
            return true;
        }
        return recipient.getInventory().addStack(portion).isEmpty();
    }

    private boolean handOverFood(ServerWorld world, HearthResident giver, HearthResident recipient, int slot) {
        ItemStack portion = foodStack(giver, slot).copyWithCount(1);
        String food = portion.getName().getString();
        if (!receiveFood(recipient, portion)) return false;
        removeFood(giver, slot);
        giver.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, recipient.getEyePos());
        giver.swingHand(Hand.MAIN_HAND);
        event(world, giver, "handoff", "Handed " + food + " to " + recipient.getName().getString() + ".");
        return true;
    }

    private boolean setDownFoodWithinReach(ServerWorld world, HearthResident giver, HearthResident recipient, int slot) {
        Vec3d reaching = recipient.getPos().subtract(giver.getPos()).multiply(1, 0, 1).normalize().multiply(0.35);
        Vec3d origin = giver.getPos().add(reaching).add(0, 0.15, 0);
        if (recipient.squaredDistanceTo(origin) > 10.24 || !visibleFrom(world, recipient, recipient.getEyePos(), origin)) return false;
        if (!visibleFrom(world, giver, giver.getEyePos(), origin)) return false;
        ItemStack portion = foodStack(giver, slot).copyWithCount(1);
        ItemEntity parcel = new ItemEntity(world, origin.x, origin.y, origin.z, portion);
        parcel.setVelocity(Vec3d.ZERO);
        if (!world.spawnEntity(parcel)) return false;
        removeFood(giver, slot);
        giver.swingHand(Hand.MAIN_HAND);
        event(world, giver, "food placement", "Set down " + portion.getName().getString() + " within reach of " + recipient.getName().getString() + ".");
        return true;
    }

    private static boolean servingFoodWithinReach(HearthResident resident, DisplayEntity.ItemDisplayEntity slot) {
        return slot.getCommandTags().contains(SERVING_SLOT) && resident.squaredDistanceTo(slot) <= 10.24
            && slot.getItemStack().contains(DataComponentTypes.FOOD);
    }

    private boolean takeFoodWithinReach(ServerWorld world, HearthResident resident) {
        for (ItemEntity item : floorProps(world, resident)) {
            ItemStack stack = item.getStack();
            if (!stack.contains(DataComponentTypes.FOOD)) continue;
            String name = stack.getName().getString();
            if (!receiveFood(resident, stack.copyWithCount(1))) continue;
            item.setStack(stack.copyWithCount(stack.getCount() - 1));
            if (item.getStack().isEmpty()) item.discard();
            event(world, resident, "food", "Picked up " + name + ".");
            return true;
        }
        for (var slot : exhibits(world, resident)) {
            if (!servingFoodWithinReach(resident, slot)) continue;
            ItemStack stack = slot.getItemStack();
            if (!receiveFood(resident, stack.copyWithCount(1))) continue;
            slot.setItemStack(stack.copyWithCount(stack.getCount() - 1));
            resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, slot.getPos());
            resident.swingHand(Hand.MAIN_HAND);
            event(world, resident, "food", "Took " + stack.getName().getString() + " from a public serving tray.");
            return true;
        }
        return false;
    }

    private boolean takeFood(ServerWorld world, HearthResident resident, BlockPos cupboard, String place) {
        if (!(world.getBlockEntity(cupboard) instanceof BarrelBlockEntity storage)) return false;
        for (int slot = 0; slot < storage.size(); slot++) {
            if (!storage.getStack(slot).contains(DataComponentTypes.FOOD)) continue;
            ItemStack portion = storage.removeStack(slot, 1);
            String name = portion.getName().getString();
            if (resident.getMainHandStack().isEmpty()) resident.equipStack(EquipmentSlot.MAINHAND, portion);
            else {
                ItemStack remaining = resident.getInventory().addStack(portion);
                if (!remaining.isEmpty()) {
                    ItemStack stayed = storage.getStack(slot);
                    if (stayed.isEmpty()) storage.setStack(slot, remaining);
                    else stayed.increment(remaining.getCount());
                    return false;
                }
            }
            storage.markDirty();
            event(world, resident, "food", "Took " + name + " from the pantry at " + place + ".");
            return true;
        }
        return false;
    }

    private static boolean withinCupboardReach(ServerWorld world, HearthResident resident, BlockPos cupboard) {
        Vec3d center = Vec3d.ofCenter(cupboard);
        if (resident.squaredDistanceTo(center) > 9) return false;
        var sight = world.raycast(new RaycastContext(resident.getEyePos(), center, RaycastContext.ShapeType.COLLIDER,
                                                     RaycastContext.FluidHandling.NONE, resident));
        return sight.getType() == HitResult.Type.MISS || sight.getBlockPos().equals(cupboard);
    }

    private java.util.List<BarrelBlockEntity> reachableCupboards(ServerWorld world, HearthResident resident) {
        return places.values().stream().flatMap(place -> java.util.Arrays.stream(place.containers()))
            .map(at -> new BlockPos(at[0], at[1], at[2])).distinct()
            .filter(pos -> withinCupboardReach(world, resident, pos)).map(world::getBlockEntity)
            .filter(BarrelBlockEntity.class::isInstance).map(BarrelBlockEntity.class::cast).toList();
    }

    private static ItemStack foodStack(HearthResident resident, int slot) {
        return slot == resident.getInventory().size() ? resident.getMainHandStack() : resident.getInventory().getStack(slot);
    }

    private static ItemStack removeFood(HearthResident resident, int slot) {
        if (slot != resident.getInventory().size()) return resident.getInventory().removeStack(slot, 1);
        ItemStack remainder = resident.getMainHandStack();
        ItemStack portion = remainder.split(1);
        resident.equipStack(EquipmentSlot.MAINHAND, remainder.isEmpty() ? ItemStack.EMPTY : remainder);
        return portion;
    }

    private int foodSlot(HearthResident resident) {
        if (resident.getMainHandStack().contains(DataComponentTypes.FOOD)) return resident.getInventory().size();
        for (int slot = 0; slot < resident.getInventory().size(); slot++) {
            if (resident.getInventory().getStack(slot).contains(DataComponentTypes.FOOD)) return slot;
        }
        return -1;
    }

    static String shortText(String input, int max) {
        if (input == null) return "";
        String cleaned = input.replaceAll("[\\p{Cntrl}\\p{Cs}]", " ").strip();
        int end = cleaned.offsetByCodePoints(0, Math.min(max, cleaned.codePointCount(0, cleaned.length())));
        return cleaned.substring(0, end);
    }

    private void event(ServerWorld world, HearthResident source, String kind, String content) {
        event(world, source, kind, content, null);
    }

    private static int speechDuration(int ticks) {
        return Math.max(20, Math.min(600, ticks));
    }

    private boolean isSpeaking(String name, long tick) {
        return tick < speakingUntil.getOrDefault(name, 0L);
    }

    private boolean canTakeSpeechTurn(HearthResident speaker, ServerPlayerEntity ember, long now) {
        return !isSpeaking(speaker.getName().getString(), now) && (now >= emberConversationUntil || !canHear(speaker, ember));
    }

    private void queueMaraReply(ServerWorld world, Order order) {
        long when = order.reply_to();
        String line = shortText(order.say(), 44);
        if (when <= lastMaraReplyTo || world.getTime() - when >= MARA_REPLY_WINDOW || line.isEmpty()
                || !"Ember".equals(order.address()) || order.audio() == null || order.audio().isBlank()) return;
        var recent = events.descendingIterator();
        while (recent.hasNext()) {
            Event bid = recent.next();
            if (bid.tick() < when) break;
            if (bid.tick() == when && bid.who().equals("Ember") && bid.kind().equals(order.reply_kind())
                    && (bid.kind().equals("vocal") || bid.kind().equals("held attention")
                        || (bid.kind().equals("gesture") && bid.content().equals("Reached toward Mara.")))
                    && java.util.Arrays.asList(bid.audience()).contains("Mara")) {
                lastMaraReplyTo = when;
                maraReply = new PendingCareReply(bid, new VoiceLine(line, order.audio(), speechDuration(order.speech_ticks())));
                return;
            }
        }
    }

    private void continueMaraReply(ServerWorld world, ServerPlayerEntity ember) {
        if (maraReply == null) return;
        long now = world.getTime();
        var pending = maraReply;
        var mara = residents(world).get("Mara");
        if (now - pending.bid().tick() >= MARA_REPLY_WINDOW || mara == null || !canHear(mara, ember)) {
            maraReply = null;
            return;
        }
        if (mara.isUsingItem() || comparisonChoice != null || now < vocalReadyTick
                || !canTakeSpeechTurn(mara, ember, now)) return;
        var offer = propOffers.get("Mara");
        var turn = dialogues.get("Mara");
        String during = offer != null && !offer.received() ? "offering an object"
            : turn != null && (turn.prop() != null || turn.display() != null) ? "showing an object"
            : "spending time together";
        var voice = pending.voice();
        speak(world, mara, voice.line(), voice.audio(), voice.ticks(),
            new CareReply(pending.bid().tick(), pending.bid().kind(), during));
        maraReply = null;
    }

    private void continueDeferredSpeech(ServerWorld world, ServerPlayerEntity ember) {
        if (deferredSpeech.isEmpty()) return;
        var cast = residents(world);
        long tick = world.getTime();
        deferredSpeech.entrySet().removeIf(entry -> {
            var pending = entry.getValue();
            var speaker = cast.get(entry.getKey());
            if (speaker == null || tick >= pending.deadline()) return true;
            if (speaker.isUsingItem() || !canTakeSpeechTurn(speaker, ember, tick)) return false;
            speakAside(world, speaker, pending.voice());
            return true;
        });
    }

    private void speakAside(ServerWorld world, HearthResident source, VoiceLine voice) {
        speak(world, source, voice.line(), voice.audio(), voice.ticks());
        for (ServerPlayerEntity listener : world.getPlayers()) {
            if (!publicName(listener).equals("Ember") && source.squaredDistanceTo(listener) <= 49
                    && source.canSee(listener)) {
                listener.sendMessage(Text.literal(source.getName().getString() + " › " + voice.line()), false);
            }
        }
    }

    private void speak(ServerWorld world, HearthResident source, String words, String audio, int duration) {
        speak(world, source, words, audio, duration, null);
    }

    private void speak(ServerWorld world, HearthResident source, String words, String audio, int duration, CareReply careReply) {
        speakingUntil.put(source.getName().getString(), world.getTime() + duration);
        event(world, source, "speech", words, audio, careReply);
    }

    private void event(ServerWorld world, HearthResident source, String kind, String content, String audio) {
        event(world, source, kind, content, audio, null);
    }

    private void event(ServerWorld world, HearthResident source, String kind, String content, String audio, CareReply careReply) {
        var players = world.getPlayers().stream().filter(listener -> source.squaredDistanceTo(listener) <= 49
            && source.canSee(listener)).map(this::publicName);
        var people = residents(world).values().stream().filter(listener -> listener != source
            && source.squaredDistanceTo(listener) <= 49 && source.canSee(listener)).map(listener -> listener.getName().getString());
        String[] hearers = java.util.stream.Stream.concat(players, people).toArray(String[]::new);
        ServerPlayerEntity ember = world.getServer().getPlayerManager().getPlayer(learner);
        double[] ear = kind.equals("speech") && canHear(source,ember) ?
            new double[] {ember.getX(),ember.getEyeY(),ember.getZ(),ember.getYaw()} : null;
        if (ear != null) emberConversationUntil = speakingUntil.get(source.getName().getString()) + 20;
        keep(new Event(world.getTime(), source.getName().getString(), kind, content,
            position(source.getEyePos()), hearers, ear, audio, null, careReply, null));
    }

    private void vocalize(ServerPlayerEntity source, VocalPulse pulse) {
        ServerWorld world = source.getServerWorld();
        long tick = world.getTime();
        if (atlas == null || !learner.equalsIgnoreCase(source.getName().getString()) || !source.isAlive()
                || world.getTickManager().isFrozen() || !pulse.fitsBody() || pulse.sequence() <= lastVocalSequence
                || tick < vocalReadyTick) return;
        if (vocalDrive != null && tick - vocalDrive.began > 20) vocalDrive = null;
        if (pulse.offset() == 0 && (vocalDrive == null || pulse.sequence() > vocalDrive.sequence)) {
            vocalDrive = new VocalAssembly(pulse, tick);
        }
        VocalAssembly drive = vocalDrive;
        if (drive == null || drive.sequence != pulse.sequence() || drive.bands.length != pulse.total()
                || drive.received != pulse.offset()) return;
        System.arraycopy(pulse.bands(), 0, drive.bands, drive.received, pulse.bands().length);
        drive.received += pulse.bands().length;
        if (drive.received < drive.bands.length) return;
        vocalDrive = null;
        String voice = tick + "-" + drive.sequence;
        Path folder = home.resolve("voice");
        try {
            Files.createDirectories(folder);
            Path stage = folder.resolve(voice + ".tmp");
            Files.write(stage, drive.bands);
            Files.move(stage, folder.resolve(voice + ".bands"), StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException failure) {
            LOGGER.warn("Could not carry Ember's vocal effort to Hearth");
            return;
        }
        lastVocalSequence = drive.sequence;
        int frames = drive.bands.length / VocalPulse.BANDS;
        vocalReadyTick = tick + Math.max(30, (4 * frames + 24) / 25 + 2);
        String[] audience = residents(world).values().stream()
            .filter(resident -> resident.squaredDistanceTo(source) <= 49 && source.canSee(resident))
            .map(resident -> resident.getName().getString()).toArray(String[]::new);
        double[] ear = {source.getX(), source.getEyeY(), source.getZ(), source.getYaw()};
        keep(new Event(tick, "Ember", "vocal", "Ember made a sound.", position(source.getEyePos()), audience, ear, voice));
        if (tick <= maraWelcomesUntil && heldAttention == null && !propOffers.containsKey("Mara")
                && java.util.Arrays.asList(audience).contains("Mara")) {
            HearthResident mara = residents(world).get("Mara");
            if (mara != null) encourage(world, mara, source);
        }
    }

    private void keep(Event encounter) {
        events.addLast(encounter);
        if (events.size() > 60) events.removeFirst();
        try {
            Files.writeString(home.resolve("events.jsonl"), JSON.toJson(encounter) + "\n", StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException failure) {
            LOGGER.warn("Could not keep a Hearth event");
        }
    }

    private java.util.List<DisplayEntity.ItemDisplayEntity> exhibits(ServerWorld world, HearthResident resident) {
        return world.getEntitiesByClass(DisplayEntity.ItemDisplayEntity.class, resident.getBoundingBox().expand(6),
            exhibit -> exhibit.getCommandTags().contains("hearth_display") && !exhibit.getItemStack().isEmpty()
                && resident.canSee(exhibit));
    }

    private int stock(ServerWorld world, Place location) {
        int count = 0;
        for (int[] at : location.containers()) {
            if (world.getBlockEntity(new BlockPos(at[0], at[1], at[2])) instanceof BarrelBlockEntity barrel) {
                for (int i = 0; i < barrel.size(); i++) count += barrel.getStack(i).getCount();
            }
        }
        return count;
    }

    private static double[] position(Vec3d xyz) {
        return new double[] {xyz.x, xyz.y, xyz.z};
    }

    private static void save(Path file, String value) throws IOException {
        Path stage = file.resolveSibling(file.getFileName() + ".tmp");
        Files.writeString(stage, value);
        Files.move(stage, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }

    private void snapshot(MinecraftServer server) throws IOException {
        ServerWorld world = server.getOverworld();
        long tick = world.getTime();
        long date = tick / DAY;
        int phase = (int)((tick % DAY) / (DAY / 4));
        JsonObject state = new JsonObject();
        state.addProperty("tick", tick);
        state.addProperty("year", 1 + date / 336);
        state.addProperty("month", 1 + (date % 336) / 28);
        state.addProperty("day", 1 + date % 28);
        state.addProperty("day_index", date);
        state.addProperty("season", SEASONS[(int)((date % 336) / 84)]);
        state.addProperty("phase", PHASES[phase]);
        state.addProperty("paused", server.getTickManager().isFrozen());
        state.addProperty("tick_rate", server.getTickManager().getTickRate());
        ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
        if (ember != null) {
            state.add("ember", JSON.toJsonTree(position(ember.getPos())));
            state.add("ember_resources", resources(ember));
            state.addProperty("ember_block_light", world.getLightLevel(LightType.BLOCK, BlockPos.ofFloored(ember.getEyePos())));
        }
        JsonArray cast = new JsonArray();
        JsonObject agendas = atlas.getAsJsonObject("agenda");
        var localCast = residents(world);
        var counter = marketSlots(world);
        var observedCounts = marketCounts(counter);
        Tally tally = readTally(world);
        if (!counter.isEmpty()) {
            var stock = new JsonObject();
            stock.add("items", JSON.toJsonTree(observedCounts));
            stock.addProperty("open_slots", (int)counter.stream().filter(slot -> slot.getItemStack().isEmpty()).count());
            if (tally != null) {
                stock.add("written", JSON.toJsonTree(tally));
                stock.addProperty("current_count", countForTally(tally, observedCounts));
            }
            state.add("market_counter", stock);
        }
        var tables = new JsonObject();
        var servingRows = new LinkedHashMap<Place, java.util.List<DisplayEntity.ItemDisplayEntity>>();
        for (Place table : servingPlaces.values()) {
            var trays = servingSlots(world, table);
            if (trays.isEmpty()) continue;
            servingRows.put(table, trays);
            tables.add(table.name(), JSON.toJsonTree(marketCounts(trays)));
        }
        state.add("serving_tables", tables);
        Place orchard = places.get("Orchard");
        if (orchard != null) {
            int[] bounds = orchard.bounds();
            int floor = orchard.door()[1];
            var fruit = world.getEntitiesByClass(ItemEntity.class,
                new Box(bounds[0], floor - 1, bounds[1], bounds[2] + 6, floor + 3, bounds[3] + 1),
                item -> item.getCommandTags().contains(WINDFALL));
            state.addProperty("orchard_windfalls", fruit.stream().mapToInt(item -> item.getStack().getCount()).sum());
        }
        for (var entry : localCast.entrySet()) {
            String name = entry.getKey();
            HearthResident actor = entry.getValue();
            JsonObject person = new JsonObject();
            person.addProperty("name", name);
            person.add("position", JSON.toJsonTree(position(actor.getPos())));
            String standing = "Street";
            int smallestArea = Integer.MAX_VALUE;
            for (Place place : places.values()) {
                int[] limit = place.bounds();
                int area = (limit[2] - limit[0] + 1) * (limit[3] - limit[1] + 1);
                if (area < smallestArea && inside(actor, place)) {
                    standing = place.name();
                    smallestArea = area;
                }
            }
            person.addProperty("place", standing);
            Physiology body = bodies.computeIfAbsent(name, unused -> new Physiology());
            person.add("felt", JSON.toJsonTree(Map.of("hunger",Math.max(0, (18 - body.nourishment) / 18),
                "chill",body.chill,"exertion",body.exertion,"soreness",body.soreness)));
            person.addProperty("can_walk", body.nourishment > 0);
            if (actor.getVehicle() instanceof BoatEntity boat) person.addProperty("seated_in_boat", boat.getName().getString());
            int portion = foodSlot(actor);
            if (portion >= 0) person.addProperty("carrying_food",foodStack(actor, portion).getName().getString());
            if (actor.isUsingItem()) person.addProperty("eating", actor.getActiveItem().getName().getString());
            Meal meal = errands.get(name);
            if (meal != null) {
                if (meal.recipient != null) person.addProperty("meal_recipient", meal.recipient);
                String task = meal.keepForOffering ? (portion >= 0 ? "Carrying a snack to offer Ember" : "Fetching a snack to offer Ember")
                    : MARKET_COUNTER.equals(meal.recipient) ? (portion >= 0 ? "Carrying stock to the Market counter"
                    : "Fetching stock for the Market counter") : meal.recipient == null ? "Getting food from a pantry"
                    : (portion >= 0 ? "Bringing food to " : "Getting food for ") + meal.recipient;
                person.addProperty("meal_errand", task);
            }
            if (agendas.has(name)) person.add("plan", agendas.getAsJsonArray(name).get(phase));
            if (goals.containsKey(name)) person.add("goal", JSON.toJsonTree(goals.get(name)));
            person.addProperty("moving", !actor.getNavigation().isIdle());
            Journey journey = journeys.get(name);
            if (journey != null && meal == null) person.addProperty("destination_on_foot", journey.destination.name());
            if (journey != null && journey.pickingUpUntil >= 0) person.addProperty("waiting_to_pick_up", true);
            if (journey != null && journey.withEmber) {
                person.addProperty("shared_outing", journey.destination.name());
                person.addProperty("waiting_for_ember", journey.waiting());
                if (journey.waiting()) person.addProperty("waited_for_ember_seconds", (tick - journey.waitingSince) / 20);
            }
            JsonArray company = new JsonArray();
            for (ServerPlayerEntity listener : world.getPlayers()) {
                if (actor.squaredDistanceTo(listener) <= 49 && actor.canSee(listener)) company.add(publicName(listener));
            }
            var remembered = neighbors.computeIfAbsent(name, key -> new HashMap<>());
            for (var neighbor : localCast.entrySet()) {
                if (neighborInView(actor, neighbor.getValue())) {
                    company.add(neighbor.getKey());
                    remembered.put(neighbor.getKey(), new Sighting(tick, position(neighbor.getValue().getPos())));
                }
            }
            person.add("nearby_people", company);
            if (company.contains(new JsonPrimitive("Ember"))) {
                var reachableLabels = servingLabels(world, actor);
                var labels = new JsonObject();
                reachableLabels.forEach((key, label) -> labels.addProperty(key, label.text()));
                if (!labels.isEmpty()) person.add("nearby_labels", labels);
                if (!labels.isEmpty() && ember != null && unobstructedView(ember)) {
                    var board = visibleSign(world, ember, ember.getEyePos());
                    if (board != null) {
                        reachableLabels.forEach((key, label) -> {
                            if (board.getPos().equals(label.pos())) person.addProperty("label_ember_is_looking_at", key);
                        });
                    }
                }
            }
            remembered.entrySet().removeIf(seen -> !remembers(seen.getValue(), tick));
            person.add("remembered_neighbors", JSON.toJsonTree(remembered.keySet().stream().sorted().toList()));
            var cupboards = reachableCupboards(world, actor);
            if (portion < 0) {
                person.addProperty("pantry_within_reach", cupboards.stream().anyMatch(cupboard ->
                    java.util.stream.IntStream.range(0, cupboard.size())
                        .anyMatch(slot -> cupboard.getStack(slot).contains(DataComponentTypes.FOOD))));
                person.addProperty("food_on_ground", floorProps(world, actor).stream()
                    .anyMatch(item -> item.getStack().contains(DataComponentTypes.FOOD)));
            }
            if (!cupboards.isEmpty()) {
                var supplies = new java.util.TreeSet<String>();
                for (BarrelBlockEntity cupboard : cupboards) {
                    for (int slot = 0; slot < cupboard.size(); slot++) {
                        ItemStack stack = cupboard.getStack(slot);
                        if (!stack.isEmpty()) supplies.add(stack.getName().getString());
                    }
                }
                person.add("cupboard_objects", JSON.toJsonTree(supplies));
            }
            String emberHand = visibleEmberHand(world, actor, ember);
            if (!emberHand.isEmpty()) person.addProperty("ember_visible_object", emberHand);
            if (!emberHand.isEmpty() && ember.isUsingItem() && ember.getActiveHand() == Hand.MAIN_HAND
                    && ember.getActiveItem().contains(DataComponentTypes.FOOD)) {
                person.addProperty("ember_eating_in_view", emberHand);
            }
            var offer = propOffers.get(name);
            if (offer != null && !offer.received()) person.addProperty("offering_object", offer.name());
            if (canHear(actor, ember) && !propOffers.isEmpty()) {
                var offeredHands = new JsonObject();
                for (String holder : propOffers.keySet()) {
                    String item = visibleSharedOffer(world, actor, localCast.get(holder), ember);
                    if (!item.isEmpty()) offeredHands.addProperty(holder, item);
                }
                if (!offeredHands.isEmpty()) person.add("visible_neighbor_offers", offeredHands);
            }
            if (ember != null && canHear(actor, ember)) person.addProperty("ember_is_being_carried", ember.hasVehicle());
            boolean emberVisible = canSeeEmber(actor, ember);
            person.addProperty("ember_in_view", emberVisible);
            if (name.equals("Mara")) {
                if (emberVisible) rememberEmber(ember, tick);
                person.addProperty("remembers_where_ember_was", maraLastSawEmber != null);
                if (maraLastFedEmber >= 0) person.addProperty("since_mara_fed_ember", tick - maraLastFedEmber);
                long sharedMeal = Math.max(0, Math.max(maraLastFedEmber, maraLastSawEmberEat));
                person.addProperty("since_ember_ate_with_mara", tick - sharedMeal);
                if (maraLastDeclinedFood >= 0) person.addProperty("since_ember_declined_food", tick - maraLastDeclinedFood);
                person.addProperty("ember_within_reach", withinFeedingReach(actor, ember));
                person.addProperty("approaching_ember", tick < maraSearchingUntil && !withinFeedingReach(actor, ember));
                if (emberVisible) person.addProperty("ember_in_arms", ember.getVehicle() == actor);
            }
            var visibleObjects = exhibits(world, actor);
            person.addProperty("food_on_table", visibleObjects.stream().anyMatch(slot -> servingFoodWithinReach(actor, slot)));
            var visibleServingCounts = new JsonObject();
            servingRows.forEach((table, trays) -> {
                if (counterVisible(world, actor, trays)) {
                    visibleServingCounts.add(SERVINGS_PREFIX + table.name(), JSON.toJsonTree(marketCounts(trays)));
                }
            });
            if (!visibleServingCounts.isEmpty()) person.add("visible_serving_counts", visibleServingCounts);
            Map<String, Integer> visibleCounts = new java.util.TreeMap<>();
            for (var display : visibleObjects) {
                var stack = display.getItemStack();
                visibleCounts.merge(stack.getName().getString(), stack.getCount(), Integer::sum);
            }
            person.add("nearby_objects", JSON.toJsonTree(visibleCounts.keySet()));
            person.add("visible_object_counts", JSON.toJsonTree(visibleCounts));
            if (counterVisible(world, actor, counter)) {
                person.add("counter_contents", JSON.toJsonTree(observedCounts));
                person.addProperty("counter_open_slots", (int)counter.stream().filter(slot -> slot.getItemStack().isEmpty()).count());
            }
            if (tallyInReach(world, actor)) {
                person.addProperty("tally_within_reach", true);
                if (tally != null) person.add("readable_tally", JSON.toJsonTree(tally));
            }
            if (openMarketSlot(world, actor) != null) person.addProperty("counter_space_within_reach", true);
            if (!actor.getMainHandStack().isEmpty() && openServingSlot(world, actor) != null) {
                person.addProperty("serving_space_within_reach", true);
            }
            var print = new JsonObject();
            for (ReadingDesk desk : readingDesks(world, actor)) print.addProperty(desk.title(), desk.page());
            if (!print.isEmpty()) person.add("nearby_print", print);
            var carryableDisplays = visibleObjects.stream().filter(display -> !display.getCommandTags().contains(FIXED_DISPLAY))
                .toList();
            person.add("carryable_displays", JSON.toJsonTree(carryableDisplays.stream()
                .map(display -> display.getItemStack().getName().getString()).distinct().sorted().toList()));
            var reachableDisplays = carryableDisplays.stream()
                .filter(display -> actor.squaredDistanceTo(display) <= 10.24)
                .map(display -> display.getItemStack().getName().getString());
            if (company.contains(new JsonPrimitive("Ember"))) {
                person.add("showable_displays", JSON.toJsonTree(visibleObjects.stream()
                    .filter(display -> showableDisplay(world, actor, ember, display))
                    .map(display -> display.getItemStack().getName().getString()).distinct().sorted().toList()));
                var options = new java.util.LinkedHashSet<java.util.List<String>>();
                var withinView = new java.util.LinkedHashSet<java.util.List<String>>();
                var reachableInView = visibleObjects.stream().filter(display -> canReachInView(world, ember, display))
                    .collect(java.util.stream.Collectors.toSet());
                for (int i = 0; i < visibleObjects.size(); i++) {
                    var first = visibleObjects.get(i);
                    for (var second : visibleObjects.subList(i + 1, visibleObjects.size())) {
                        if (canCompare(first, second)) {
                            var names = java.util.List.of(itemName(first), itemName(second));
                            options.add(names);
                            if (reachableInView.contains(first) && reachableInView.contains(second)) {
                                withinView.add(names);
                            }
                        }
                    }
                }
                person.add("comparison_pairs", JSON.toJsonTree(options.stream().limit(12).toList()));
                if (!withinView.isEmpty()) person.add("comparison_pairs_in_view", JSON.toJsonTree(withinView));
            }
            var reachableFloor = floorProps(world, actor).stream().map(item -> item.getStack().getName().getString());
            person.add("reachable_objects", JSON.toJsonTree(java.util.stream.Stream.concat(reachableDisplays, reachableFloor)
                .distinct().sorted().toList()));
            person.addProperty("object_in_hand", heldName(actor));
            JsonArray pockets = new JsonArray();
            for (int slot = 0; slot < actor.getInventory().size(); slot++) {
                ItemStack pocketed = actor.getInventory().getStack(slot);
                if (!pocketed.isEmpty()) pockets.add(pocketed.getName().getString());
            }
            person.add("pocketed_objects", pockets);
            Dialogue ongoing = dialogues.get(name);
            if (ongoing != null && ongoing.leaveAfter() == 0 && ongoing.prop() != null) {
                person.addProperty("presenting_object", ongoing.prop());
            }
            if (ongoing != null && ongoing.display() != null) {
                person.addProperty("presenting_display", ongoing.display().getItemStack().getName().getString());
            }
            if (ongoing != null && ongoing.label() != null) {
                person.addProperty("reading_label", ongoing.label().text());
            }
            if (ongoing != null && ongoing.handReference() != null && ongoing.referent() != null
                    && ongoing.referent().startsWith(OFFERED_BY)) {
                person.addProperty("referencing_neighbor_offer", true);
            }
            if (isSpeaking(name, tick) || deferredSpeech.containsKey(name) || (ongoing != null && ongoing.leaveAfter() > tick)) {
                person.addProperty("speaking", true);
            }
            if (ongoing != null && ongoing.leaveAfter() == 0
                    && (marketView(ongoing.referent()) || servingView(ongoing.referent()) != null)) {
                person.addProperty("presenting_counter", ongoing.referent());
            }
            if (ongoing != null && ongoing.comparison() != null) {
                person.addProperty("presenting_comparison", ongoing.comparison().names());
                if (ongoing.preparation().destination != null) person.addProperty("guiding_comparison", true);
            }
            if (comparisonChoice != null && comparisonChoice.speaker == actor && tick < comparisonChoice.until) {
                person.addProperty("waiting_for_comparison_response", true);
            }
            String endedOuting = "Ended the outing to ";
            var recentEvents = events.descendingIterator();
            while (recentEvents.hasNext()) {
                Event occurrence = recentEvents.next();
                long age = tick - occurrence.tick();
                if (age > 900) break;
                if (!name.equals(occurrence.who())) continue;
                if (age < 400 && java.util.List.of("servings view", "counted portions", "servings missed").contains(occurrence.kind())) {
                    person.addProperty("recent_servings_view", true);
                }
                if (!person.has("recent_route_failure") && occurrence.kind().equals("walk")
                        && occurrence.content().startsWith("Route unavailable to ")) {
                    person.addProperty("recent_route_failure", occurrence.content());
                }
                if (name.equals("Mara") && !person.has("recent_ended_outing") && occurrence.kind().equals("walk")
                        && occurrence.content().startsWith(endedOuting)) {
                    person.addProperty("recent_ended_outing", occurrence.content()
                        .substring(endedOuting.length(), occurrence.content().length() - 1));
                }
                if (age <= 400 && occurrence.kind().equals("care")
                        && occurrence.content().equals("Could not find food in the reachable pantries.")) {
                    person.addProperty("recent_meal_failure", true);
                }
                if (age <= 400 && occurrence.kind().equals("compared") && !person.has("recent_comparison")) {
                    person.addProperty("recent_comparison", occurrence.content());
                }
                if (age <= 300 && occurrence.kind().equals("read label") && !person.has("recent_label_read")) {
                    person.addProperty("recent_label_read", occurrence.content());
                }
                if (age <= 480 && occurrence.kind().equals("neighbor hand reference") && !person.has("recent_neighbor_reference")) {
                    person.addProperty("recent_neighbor_reference", occurrence.content());
                }
                if (age <= 450 && !person.has("recent_presentation") && (occurrence.kind().equals("showed")
                        || occurrence.kind().equals("showed display") || occurrence.kind().equals("show missed"))) {
                    person.addProperty("recent_presentation", !occurrence.kind().equals("show missed")
                        ? "Brought " + occurrence.content() + " into Ember's view." : occurrence.content());
                }
            }
            cast.add(person);
        }
        state.add("residents", cast);
        state.add("events", JSON.toJsonTree(events));
        JsonObject rooms = new JsonObject();
        for (Place place : places.values()) rooms.addProperty(place.name(),stock(world,place));
        state.add("inventory", rooms);
        save(home.resolve("observer.json"), JSON.toJson(state));
    }

    private static JsonObject resources(ServerPlayerEntity ember) {
        JsonObject view = new JsonObject();
        view.addProperty("food", ember.getHungerManager().getFoodLevel());
        view.addProperty("can_walk", ember.getHungerManager().getFoodLevel() > 0);
        view.addProperty("saturation", ember.getHungerManager().getSaturationLevel());
        view.addProperty("health", ember.getHealth());
        view.addProperty("max_health", ember.getMaxHealth());
        var pockets = ember.getInventory();
        view.addProperty("selected_slot", pockets.selectedSlot);
        JsonArray items = new JsonArray();
        for (int slot = 0; slot < pockets.size(); slot++) {
            ItemStack stack = pockets.getStack(slot);
            if (stack.isEmpty()) continue;
            JsonObject item = new JsonObject();
            item.addProperty("slot", slot);
            item.addProperty("name", stack.getName().getString());
            item.addProperty("count", stack.getCount());
            items.add(item);
        }
        view.add("inventory", items);
        return view;
    }
}
