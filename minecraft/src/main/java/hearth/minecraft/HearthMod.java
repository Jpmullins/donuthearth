package hearth.minecraft;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerEntityEvents;
import net.fabricmc.fabric.api.event.player.UseEntityCallback;
import net.fabricmc.fabric.api.message.v1.ServerMessageEvents;
import net.fabricmc.fabric.api.networking.v1.PayloadTypeRegistry;
import net.fabricmc.fabric.api.networking.v1.ServerPlayNetworking;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.block.entity.BarrelBlockEntity;
import net.minecraft.block.entity.SignBlockEntity;
import net.minecraft.command.argument.EntityAnchorArgumentType;
import net.minecraft.component.DataComponentTypes;
import net.minecraft.component.type.FoodComponent;
import net.minecraft.entity.passive.VillagerEntity;
import net.minecraft.entity.decoration.DisplayEntity;
import net.minecraft.item.ItemStack;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.ActionResult;
import net.minecraft.util.Hand;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Box;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.World;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

public final class HearthMod implements ModInitializer {
    static final Gson JSON = new Gson();
    private static final Logger LOGGER = LoggerFactory.getLogger("Hearth");
    private static final long DAY = 1920;
    private static final String[] PHASES = {"Morning", "Midday", "Afternoon", "Evening"};
    private static final String[] SEASONS = {"Spring", "Summer", "Autumn", "Winter"};

    private final Map<String, Place> places = new LinkedHashMap<>();
    private final Map<String, Goal> goals = new HashMap<>();
    private final Map<String, Physiology> bodies = new HashMap<>();
    private final Map<String, Dialogue> dialogues = new HashMap<>();
    private final ArrayDeque<Event> events = new ArrayDeque<>();
    private final ArrayDeque<VillagerEntity> legacyResidents = new ArrayDeque<>();
    private Path home;
    private JsonObject atlas;
    private String learner = "Ember";
    private long lastBodyTick = -1;
    private long calendarSlot = -1;
    private Vec3d maraLastSawEmber;
    private Vec3d maraSearchTarget;
    private long maraSearchingUntil;
    private long lastVocalTick = -60;
    private long lastVocalSequence = -1;
    private long lastReachTick = -60;

    record Place(String name, int[] bounds, int[] door, int[] notice, boolean rooms, int[][] containers,
                 String[] original_stock) {}
    record Goal(String intent, String destination) {}
    record Event(long tick, String who, String kind, String content, double[] origin, String[] audience, double[] ear,
                 String voice) {}
    record Order(String resident, String goal, String visit, String say, String carry, String lookAt, String note,
                 String food, String address, boolean seek) {}
    record Dialogue(String line, Place next, long deadline, long leaveAfter) {}
    record Clock(String operation, float rate) {}
    static final class Physiology {
        double nourishment = 16.0;
        double chill = 0.0;
        double exertion = 0.0;
        double soreness = 0.0;
    }

    @Override
    public void onInitialize() {
        home = FabricLoader.getInstance().getConfigDir().resolve("hearth");
        readAtlas();
        HearthResident.register();
        ServerEntityEvents.ENTITY_LOAD.register((entity, world) -> {
            if (atlas != null && world.getRegistryKey().equals(World.OVERWORLD) && entity instanceof VillagerEntity villager) {
                legacyResidents.addLast(villager);
            }
        });
        PayloadTypeRegistry.playC2S().register(VocalPulse.ID, VocalPulse.CODEC);
        ServerPlayNetworking.registerGlobalReceiver(VocalPulse.ID, (pulse, context) -> vocalize(context.player(), pulse));
        ServerTickEvents.END_SERVER_TICK.register(this::update);
        UseEntityCallback.EVENT.register((player, world, hand, target, hit) -> {
            if (atlas == null || !(world instanceof ServerWorld) || !learner.equalsIgnoreCase(player.getName().getString())
                    || !(target instanceof HearthResident resident) || !resident.getCommandTags().contains("hearth_resident")) {
                return ActionResult.PASS;
            }
            long tick = world.getTime();
            if (hand == Hand.MAIN_HAND && !world.getTickManager().isFrozen() && tick - lastReachTick >= 60) {
                lastReachTick = tick;
                String name = resident.getName().getString();
                keep(new Event(tick, "Ember", "gesture", "Reached toward " + name + ".", position(player.getEyePos()),
                               new String[] {name}, null, null));
            }
            return ActionResult.SUCCESS;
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
                                "Go on a visit", StringArgumentType.getString(context, "place"), "", "", "", "", "", "", false)) ? 1 : 0))))));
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
        if (atlas == null || server.getTicks() % 10 != 0) return;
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
            updateCalendar(world);
            if (!server.getTickManager().isFrozen()) {
                ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
                if (world.getTime() < maraSearchingUntil) followEmber(world, ember);
                continueDialogues(world, ember);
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
        board.setText(board.getFrontText()
            .withMessage(0,Text.literal("Calendar"))
            .withMessage(1,Text.literal("Year " + (1+day/336) + " / Month " + (1+(day%336)/28)))
            .withMessage(2,Text.literal((1+day%28) + " / " + phase))
            .withMessage(3,Text.literal(notice)),true);
    }

    private void walk(ServerWorld world, HearthResident resident, Place place) {
        int[] door = place.door();
        boolean accepted = resident.getNavigation().startMovingTo(door[0] + 0.5, door[1], door[2] + 0.5, 0.68);
        event(world, resident, "walk", accepted ? place.name() : "Route unavailable to " + place.name());
    }

    private void continueDialogues(ServerWorld world, ServerPlayerEntity ember) {
        if (dialogues.isEmpty()) return;
        Map<String, HearthResident> cast = residents(world);
        long now = world.getTime();
        for (var incoming : dialogues.entrySet().stream().toList()) {
            String name = incoming.getKey();
            Dialogue turn = incoming.getValue();
            HearthResident speaker = cast.get(name);
            if (speaker == null || now >= turn.deadline()) {
                dialogues.remove(name);
            } else if (turn.leaveAfter() == 0 && canHear(speaker, ember)) {
                speaker.getNavigation().stop();
                event(world, speaker, "speech", turn.line());
                dialogues.put(name, new Dialogue(turn.line(),turn.next(),turn.deadline(),now+20+2*turn.line().length()));
                if (name.equals("Mara") && turn.next() != null) maraSearchingUntil = 0;
            } else if (turn.leaveAfter() != 0 && now >= turn.leaveAfter()) {
                if (turn.next() != null) walk(world,speaker,turn.next());
                dialogues.remove(name);
            }
        }
    }

    private static boolean canHear(HearthResident person, ServerPlayerEntity listener) {
        return listener != null && person.squaredDistanceTo(listener) <= 49 && person.canSee(listener);
    }

    private static boolean canSeeEmber(HearthResident resident, ServerPlayerEntity ember) {
        return ember != null && ember.isAlive() && resident.squaredDistanceTo(ember) <= 196 && resident.canSee(ember);
    }

    private void followEmber(ServerWorld world, ServerPlayerEntity ember) {
        HearthResident mara = residents(world).get("Mara");
        if (mara == null || (ember != null && ember.getVehicle() == mara)) return;
        if (canSeeEmber(mara, ember)) maraLastSawEmber = ember.getPos();
        Vec3d seen = maraLastSawEmber;
        if (seen == null) return;
        if (mara.squaredDistanceTo(seen) <= 5.5) {
            mara.getNavigation().stop();
            maraSearchTarget = null;
        } else if (maraSearchTarget == null || seen.squaredDistanceTo(maraSearchTarget) > 2) {
            var route = mara.getNavigation();
            if (route.startMovingTo(seen.x, seen.y, seen.z, 0.78)) maraSearchTarget = seen;
        }
    }

    private void tickBodies(MinecraftServer server) throws IOException {
        ServerWorld world = server.getOverworld();
        long tick = world.getTime();
        long elapsed = lastBodyTick < 0 ? 0 : Math.min(40, Math.max(0, tick - lastBodyTick));
        lastBodyTick = tick;
        if (elapsed == 0) return;
        boolean winter = (tick / DAY) % 336 >= 252;
        for (var entry : residents(world).entrySet()) {
            HearthResident resident = entry.getValue();
            Physiology felt = bodies.computeIfAbsent(entry.getKey(), unused -> new Physiology());
            double speed = resident.getVelocity().horizontalLength();
            double cold = resident.isTouchingWater() ? 0.66 :
                winter && world.isSkyVisible(resident.getBlockPos()) ? 0.42 : 0.0;
            felt.chill += 0.08 * (cold - felt.chill);
            felt.exertion += 0.10 * (Math.min(speed * 4.0, 1.0) - felt.exertion);
            double pain = resident.horizontalCollision ? 0.18 : 0.0;
            felt.soreness += 0.12 * (pain - felt.soreness);
            felt.nourishment = Math.max(0.0, felt.nourishment - elapsed * (0.0015 + 0.009 * speed + 0.002 * felt.chill));
        }
        ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
        if (ember != null) ember.addExhaustion(elapsed * 0.013f);
        if (tick % 100 < elapsed) {
            save(home.resolve("bodies.json"), JSON.toJson(bodies));
            if (maraLastSawEmber != null) save(home.resolve("mara-last-saw-ember.json"), JSON.toJson(position(maraLastSawEmber)));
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
        HearthResident resident = residents(world).get(order.resident());
        if (resident == null) return false;
        Place place = places.get(order.visit());
        Goal previous = goals.get(order.resident());
        String destination = place != null ? place.name() : previous == null ? "" : previous.destination();
        String spoken = shortText(order.say(), 105);
        boolean addressed = "Ember".equals(order.address()) && !spoken.isEmpty();
        ServerPlayerEntity ember = server.getPlayerManager().getPlayer(learner);
        boolean seeking = order.resident().equals("Mara") && (order.seek() || (addressed && !canHear(resident, ember)))
            && (canSeeEmber(resident, ember) || maraLastSawEmber != null) && (ember == null || ember.getVehicle() != resident);
        if (order.resident().equals("Mara")) {
            maraSearchingUntil = seeking ? world.getTime() + 440 : 0;
            maraSearchTarget = null;
        }
        if (seeking) {
            followEmber(world, ember);
            event(world, resident, "walk", "Looking for Ember where she was last seen.");
            if (order.seek()) place = null;
        } else if (place != null && !addressed) walk(world,resident,place);
        goals.put(order.resident(), new Goal(shortText(order.goal(), 100), destination));
        if (ember != null && resident.squaredDistanceTo(ember) <= 9 && resident.canSee(ember)
                && order.resident().equals("Mara")) {
            if ("pick up".equals(order.carry()) && ember.startRiding(resident, true)) {
                event(world, resident, "carry", "Mara picked Ember up.");
            } else if ("set down".equals(order.carry()) && ember.getVehicle() == resident) {
                ember.stopRiding();
                event(world, resident, "carry", "Mara set Ember down.");
            }
        }
        useFood(world, resident, ember, order.food());
        Place pointing = places.get(order.lookAt());
        if (pointing != null) {
            int[] marker = pointing.notice();
            Vec3d toward = new Vec3d(marker[0] + 0.5, marker[1] + 0.5, marker[2] + 0.5);
            if (resident.squaredDistanceTo(toward) <= 144) {
                resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, toward);
                resident.swingHand(Hand.MAIN_HAND);
                event(world, resident, "point", pointing.name());
            }
        } else if (order.lookAt() != null && !order.lookAt().isBlank()) {
            for (var display : exhibits(world, resident)) {
                if (display.getItemStack().getName().getString().equals(order.lookAt())) {
                    resident.lookAt(EntityAnchorArgumentType.EntityAnchor.EYES, display.getPos());
                    resident.swingHand(Hand.MAIN_HAND);
                    event(world, resident, "point", order.lookAt());
                    break;
                }
            }
        }
        String posted = shortText(order.note(), 57);
        if (!posted.isEmpty()) {
            for (Place site : places.values()) {
                int[] mark = site.notice();
                if (resident.squaredDistanceTo(mark[0] + 0.5, mark[1], mark[2] + 0.5) <= 16 &&
                        world.getBlockEntity(new BlockPos(mark[0], mark[1], mark[2])) instanceof SignBlockEntity board) {
                    var writing = board.getFrontText();
                    for (int row = 1; row < 4; row++) {
                        int from = Math.min(posted.length(), (row - 1) * 19);
                        int to = Math.min(posted.length(), row * 19);
                        writing = writing.withMessage(row, Text.literal(posted.substring(from, to)));
                    }
                    board.setText(writing, true);
                    event(world, resident, "note", posted);
                    break;
                }
            }
        }
        if (addressed) {
            dialogues.put(order.resident(),new Dialogue(spoken,place,world.getTime()+500,0));
            if (canHear(resident,ember)) resident.getNavigation().stop();
            else if (!seeking) {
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
        } else if (!spoken.isEmpty()) {
            event(world, resident, "speech", spoken);
            for (ServerPlayerEntity listener : world.getPlayers()) {
                if (!publicName(listener).equals("Ember") && resident.squaredDistanceTo(listener) <= 49
                        && resident.canSee(listener)) {
                    listener.sendMessage(Text.literal(resident.getName().getString() + " › " + spoken), false);
                }
            }
        }
        return true;
    }

    private void useFood(ServerWorld world, HearthResident resident, ServerPlayerEntity learner, String option) {
        if (option == null || option.isBlank()) return;
        int held = foodSlot(resident);
        if ("take food".equals(option) && held < 0) {
            for (Place place : places.values()) {
                for (int[] at : place.containers()) {
                    if (resident.squaredDistanceTo(at[0] + 0.5, at[1], at[2] + 0.5) > 9
                            || !(world.getBlockEntity(new BlockPos(at[0], at[1], at[2])) instanceof BarrelBlockEntity storage)) continue;
                    for (int slot = 0; slot < storage.size(); slot++) {
                        if (storage.getStack(slot).contains(DataComponentTypes.FOOD)) {
                            ItemStack taken = storage.removeStack(slot, 1);
                            ItemStack remaining = resident.getInventory().addStack(taken);
                            if (!remaining.isEmpty()) {
                                ItemStack stayed = storage.getStack(slot);
                                if (stayed.isEmpty()) storage.setStack(slot, remaining);
                                else stayed.increment(remaining.getCount());
                                return;
                            }
                            storage.markDirty();
                            event(world, resident, "food", "Took " + taken.getName().getString() + " from the stock.");
                            return;
                        }
                    }
                }
            }
            return;
        }
        if (held < 0) return;
        ItemStack portion = resident.getInventory().getStack(held);
        FoodComponent nutrition = portion.get(DataComponentTypes.FOOD);
        if (nutrition == null) return;
        String food = portion.getName().getString();
        if ("eat".equals(option)) {
            Physiology felt = bodies.computeIfAbsent(resident.getName().getString(), unused -> new Physiology());
            felt.nourishment = Math.min(20.0, felt.nourishment + nutrition.nutrition());
            resident.eatFood(world, resident.getInventory().removeStack(held, 1), nutrition);
            event(world, resident, "food", "Ate " + food + ".");
        } else if ("feed Ember".equals(option) && "Mara".equals(resident.getName().getString())
                && learner != null && resident.squaredDistanceTo(learner) <= 6.25 && resident.canSee(learner)) {
            learner.eatFood(world, resident.getInventory().removeStack(held, 1), nutrition);
            event(world, resident, "feeding", "Fed Ember " + food + ".");
        } else if ("set food down".equals(option)) {
            resident.dropStack(resident.getInventory().removeStack(held, 1));
            event(world, resident, "food", "Set down " + food + ".");
        }
    }

    private int foodSlot(HearthResident resident) {
        for (int slot = 0; slot < resident.getInventory().size(); slot++) {
            if (resident.getInventory().getStack(slot).contains(DataComponentTypes.FOOD)) return slot;
        }
        return -1;
    }

    static String shortText(String input, int max) {
        if (input == null) return "";
        String cleaned = input.replaceAll("[\\p{Cntrl}]", " ").strip();
        return cleaned.substring(0, Math.min(max, cleaned.length()));
    }

    private void event(ServerWorld world, HearthResident source, String kind, String content) {
        var players = world.getPlayers().stream().filter(listener -> source.squaredDistanceTo(listener) <= 49
            && source.canSee(listener)).map(this::publicName);
        var people = residents(world).values().stream().filter(listener -> listener != source
            && source.squaredDistanceTo(listener) <= 49 && source.canSee(listener)).map(listener -> listener.getName().getString());
        String[] hearers = java.util.stream.Stream.concat(players, people).toArray(String[]::new);
        ServerPlayerEntity ember = world.getServer().getPlayerManager().getPlayer(learner);
        double[] ear = kind.equals("speech") && canHear(source,ember) ?
            new double[] {ember.getX(),ember.getEyeY(),ember.getZ(),ember.getYaw()} : null;
        keep(new Event(world.getTime(), source.getName().getString(), kind, content, position(source.getEyePos()), hearers, ear, null));
    }

    private void vocalize(ServerPlayerEntity source, VocalPulse pulse) {
        ServerWorld world = source.getServerWorld();
        long tick = world.getTime();
        if (atlas == null || !learner.equalsIgnoreCase(source.getName().getString()) || !source.isAlive()
                || world.getTickManager().isFrozen() || !pulse.fitsBody() || pulse.sequence() <= lastVocalSequence
                || tick - lastVocalTick < 30) return;
        String voice = tick + "-" + pulse.sequence();
        Path folder = home.resolve("voice");
        try {
            Files.createDirectories(folder);
            Path stage = folder.resolve(voice + ".tmp");
            Files.write(stage, pulse.bands());
            Files.move(stage, folder.resolve(voice + ".bands"), StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException failure) {
            LOGGER.warn("Could not carry Ember's vocal effort to Hearth");
            return;
        }
        lastVocalSequence = pulse.sequence();
        lastVocalTick = tick;
        String[] audience = residents(world).values().stream()
            .filter(resident -> resident.squaredDistanceTo(source) <= 49 && source.canSee(resident))
            .map(resident -> resident.getName().getString()).toArray(String[]::new);
        double[] ear = {source.getX(), source.getEyeY(), source.getZ(), source.getYaw()};
        keep(new Event(tick, "Ember", "vocal", "Ember made a sound.", position(source.getEyePos()), audience, ear, voice));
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
            exhibit -> exhibit.getCommandTags().contains("hearth_display") && resident.canSee(exhibit));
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
        }
        JsonArray cast = new JsonArray();
        JsonObject agendas = atlas.getAsJsonObject("agenda");
        for (var entry : residents(world).entrySet()) {
            String name = entry.getKey();
            HearthResident actor = entry.getValue();
            JsonObject person = new JsonObject();
            person.addProperty("name", name);
            person.add("position", JSON.toJsonTree(position(actor.getPos())));
            String standing = "Street";
            for (Place place : places.values()) {
                int[] limit = place.bounds();
                if (actor.getX() >= limit[0] && actor.getX() <= limit[2] + 1
                        && actor.getZ() >= limit[1] && actor.getZ() <= limit[3] + 1) {
                    standing = place.name();
                    break;
                }
            }
            person.addProperty("place", standing);
            Physiology body = bodies.computeIfAbsent(name, unused -> new Physiology());
            person.add("felt", JSON.toJsonTree(Map.of("discomfort",Math.max(0, (18 - body.nourishment) / 18),
                "chill",body.chill,"exertion",body.exertion,"soreness",body.soreness)));
            int portion = foodSlot(actor);
            if (portion >= 0) person.addProperty("carrying_food",actor.getInventory().getStack(portion).getName().getString());
            if (agendas.has(name)) person.add("plan", agendas.getAsJsonArray(name).get(phase));
            if (goals.containsKey(name)) person.add("goal", JSON.toJsonTree(goals.get(name)));
            person.addProperty("moving", !actor.getNavigation().isIdle());
            JsonArray company = new JsonArray();
            for (ServerPlayerEntity listener : world.getPlayers()) {
                if (actor.squaredDistanceTo(listener) <= 49 && actor.canSee(listener)) company.add(publicName(listener));
            }
            person.add("nearby_people", company);
            if (name.equals("Mara")) {
                boolean visible = canSeeEmber(actor, ember);
                if (visible) maraLastSawEmber = ember.getPos();
                person.addProperty("ember_in_view", visible);
                person.addProperty("remembers_where_ember_was", maraLastSawEmber != null);
                if (visible) person.addProperty("ember_in_arms", ember.getVehicle() == actor);
            }
            person.add("nearby_objects", JSON.toJsonTree(exhibits(world, actor).stream()
                .map(exhibit -> exhibit.getItemStack().getName().getString()).distinct().sorted().toList()));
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
