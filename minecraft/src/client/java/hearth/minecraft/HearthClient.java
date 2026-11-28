package hearth.minecraft;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.event.player.UseBlockCallback;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.DisconnectedScreen;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.gui.screen.ingame.AbstractSignEditScreen;
import net.minecraft.client.gui.screen.ingame.BookScreen;
import net.minecraft.client.gui.screen.ingame.HandledScreen;
import net.minecraft.client.gui.screen.ingame.LecternScreen;
import net.minecraft.client.gui.screen.multiplayer.ConnectScreen;
import net.minecraft.client.network.ServerAddress;
import net.minecraft.client.network.ServerInfo;
import net.minecraft.client.option.Perspective;
import net.minecraft.client.util.ScreenshotRecorder;
import net.minecraft.block.Blocks;
import net.minecraft.block.entity.SignBlockEntity;
import net.minecraft.network.packet.c2s.play.UpdateSelectedSlotC2SPacket;
import net.minecraft.screen.LecternScreenHandler;
import net.minecraft.text.StringVisitable;
import net.minecraft.text.Style;
import net.minecraft.util.ActionResult;
import net.minecraft.util.Hand;
import net.minecraft.util.hit.HitResult;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.RaycastContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.Base64;
import java.util.stream.Collectors;

/** The optional learner client exchanges rendered light, bodily signals, and relative motor drives. */
public final class HearthClient implements ClientModInitializer {
    private static final Logger LOGGER = LoggerFactory.getLogger("Hearth body");
    private static final int WIDTH = 160;
    private static final int HEIGHT = 90;
    private static final int SUSTAIN_TICKS = 44;
    private static final int START_USE_TICKS = 4;
    private static HearthClient enabled;

    record Effort(float yaw, float pitch, boolean forward, boolean backward, boolean left, boolean right,
                  boolean jump, boolean crouch, boolean reach, boolean touch, int cycle, boolean release, int ticks,
                  int sustainedReach) {}

    private Path home;
    private int age;
    private int holding;
    private int strideHolding;
    private int reachHolding;
    private int reachStarting;
    private boolean tapReach;
    private double sensation;
    private double comfort;
    private final Stamina stamina = new Stamina();
    private long newestCommand = -1;
    private long latestSound = -1;
    private long newestVoice = -1;
    private int disconnectedTicks;
    private int respawnWait;
    private int senseStride = 5;
    private int displayStride = 10;
    private boolean fasterClock;
    private int lastSense;
    private int lastDisplay;
    private long sampledFrames;

    @Override
    public void onInitializeClient() {
        ResidentRenderer.register();
        if (!Boolean.getBoolean("hearth.agent")) return;
        home = FabricLoader.getInstance().getConfigDir().resolve("hearth-agent");
        try {
            Files.createDirectories(home);
            Path fitness = home.resolve("conditioning-v2.txt");
            if (Files.isRegularFile(fitness)) stamina.restoreCapacity(Double.parseDouble(Files.readString(fitness)));
            else {
                Path previous = home.resolve("conditioning.txt");
                if (Files.isRegularFile(previous)) stamina.restoreOlderCapacity(Double.parseDouble(Files.readString(previous)));
            }
        } catch (NumberFormatException failure) {
            LOGGER.warn("Could not read Hearth conditioning, using the starting reserve");
        } catch (IOException failure) {
            LOGGER.error("Could not create the Hearth body exchange", failure);
            return;
        }
        enabled = this;
        UseBlockCallback.EVENT.register((player, world, hand, hit) ->
            world.isClient() && (world.getBlockEntity(hit.getBlockPos()) instanceof SignBlockEntity
                || world.getBlockState(hit.getBlockPos()).isOf(Blocks.POLISHED_ANDESITE_SLAB))
                ? ActionResult.SUCCESS : ActionResult.PASS);
        ClientPlayNetworking.registerGlobalReceiver(ComfortPulse.ID, (pulse, context) -> comfort = 1);
        ClientTickEvents.END_CLIENT_TICK.register(this::tick);
    }

    private void tick(MinecraftClient client) {
        if (client.player == null || client.world == null) {
            release(client);
            String server = System.getProperty("hearth.agentServer");
            if (server != null && server.startsWith("127.0.0.1:") && client.isFinishedLoading() &&
                    (client.currentScreen instanceof TitleScreen || client.currentScreen instanceof DisconnectedScreen) &&
                    ++disconnectedTicks % 100 == 0) {
                ConnectScreen.connect(new TitleScreen(), client, ServerAddress.parse(server),
                    new ServerInfo("Hearth",server,ServerInfo.ServerType.OTHER), true, null);
            }
            return;
        }
        disconnectedTicks = 0;
        if (!client.player.isAlive()) {
            release(client);
            if (++respawnWait % 20 == 1) client.player.requestRespawn();
            return;
        }
        respawnWait = 0;
        if (client.currentScreen instanceof AbstractSignEditScreen) client.setScreen(null);
        client.options.hudHidden = true;
        client.options.setPerspective(Perspective.FIRST_PERSON);
        try {
            var gait = client.player.getVelocity();
            var options = client.options;
            boolean legEffort = options.forwardKey.isPressed() || options.backKey.isPressed() || options.leftKey.isPressed()
                || options.rightKey.isPressed() || options.jumpKey.isPressed();
            stamina.tick(gait.x, gait.z, legEffort && !client.player.hasVehicle(), client.player.horizontalCollision,
                client.player.isOnGround(), client.world.getTime());
            if (holding > 0 && --holding == 0) releaseMomentary(client);
            if (strideHolding > 0 && --strideHolding == 0) releaseStride(client);
            if (reachHolding > 0) {
                reachHolding--;
                reachStarting = Math.max(0, reachStarting - 1);
                if (reachStarting == 0 && !client.player.isUsingItem()) reachHolding = 0;
            }
            if (client.currentScreen != null) cancelSustainedReach();
            readEffort(client);
            options.useKey.setPressed(client.currentScreen == null && (tapReach || reachHolding > 0));
            if (age % 4 == 0) readVoice(client);
            float depletion = MathHelper.clamp((18.0f - client.player.getHungerManager().getFoodLevel()) / 16.0f, 0, 1);
            sensation += 0.08 * (depletion - sensation);
            comfort *= 0.94;
            if (comfort < 0.01) comfort = 0;
            if (++age % 20 == 0) profile();
            if (age % 100 == 0) {
                Path stage = home.resolve("conditioning.tmp");
                Files.writeString(stage, Double.toString(stamina.capacity()));
                Files.move(stage, home.resolve("conditioning-v2.txt"), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException | RuntimeException failure) {
            if (age % 100 == 0) LOGGER.warn("Hearth body exchange paused: {}", failure.getMessage());
        }
    }

    public static boolean accelerateClock() {
        return enabled != null && enabled.fasterClock;
    }

    public static boolean rendersOwnHand() {
        return enabled != null;
    }

    public static void rendered(MinecraftClient client, float fraction) {
        if (enabled == null || client.player == null || !client.player.isAlive() || client.world == null) return;
        enabled.observe(client,fraction);
    }

    private void observe(MinecraftClient client,float fraction) {
        boolean senses = age - lastSense >= senseStride;
        boolean display = displayStride > 0 && age - lastDisplay >= displayStride;
        if (!(senses || display)) return;
        if (senses) lastSense = age;
        if (display) lastDisplay = age;
        try {
            expose(client,senses,display,fraction);
        } catch (IOException | RuntimeException failure) {
            if (age % 100 == 0) LOGGER.warn("Hearth camera exchange paused: {}", failure.getMessage());
        }
    }

    private void profile() throws IOException {
        Path configuration = home.resolve("capture.json");
        if (!Files.isRegularFile(configuration)) return;
        JsonObject settings = JsonParser.parseString(Files.readString(configuration)).getAsJsonObject();
        if (settings.has("senseStride")) senseStride = MathHelper.clamp(settings.get("senseStride").getAsInt(),1,80);
        if (settings.has("displayStride")) displayStride = MathHelper.clamp(settings.get("displayStride").getAsInt(),0,80);
        fasterClock = settings.has("clockFollowsServer") && settings.get("clockFollowsServer").getAsBoolean()
            && System.getProperty("hearth.agentServer", "").startsWith("127.0.0.1:");
    }

    private void readEffort(MinecraftClient client) throws IOException {
        Path inbox = home.resolve("effort.json");
        if (!Files.isRegularFile(inbox)) return;
        JsonObject message = JsonParser.parseString(Files.readString(inbox)).getAsJsonObject();
        if (!message.has("sequence") || message.get("sequence").getAsLong() <= newestCommand) return;
        Effort effort = HearthMod.JSON.fromJson(message, Effort.class);
        newestCommand = message.get("sequence").getAsLong();
        if (client.currentScreen instanceof LecternScreen lectern) {
            release(client);
            var handler = lectern.getScreenHandler();
            if (effort.backward()) lectern.close();
            else if (effort.reach()) client.interactionManager.clickButton(handler.syncId, LecternScreenHandler.NEXT_PAGE_BUTTON_ID);
            else if (effort.touch()) client.interactionManager.clickButton(handler.syncId, LecternScreenHandler.PREVIOUS_PAGE_BUTTON_ID);
            return;
        }
        if (effort.backward() && client.currentScreen instanceof HandledScreen<?>) client.player.closeHandledScreen();
        var options = client.options;
        client.player.setYaw(client.player.getYaw() + MathHelper.clamp(effort.yaw(), -18, 18));
        float pitch = client.player.getPitch();
        float tilt = MathHelper.clamp(effort.pitch(), -14, 14);
        client.player.setPitch(tilt == 0 ? MathHelper.lerp(0.18f, pitch, 8)
                                        : MathHelper.clamp(pitch + tilt, -80, 80));
        boolean stopUsing = effort.sustainedReach() == 2;
        if (stopUsing) {
            cancelSustainedReach();
            if (client.player.isUsingItem()) client.interactionManager.stopUsingItem(client.player);
        }
        // Putting away or letting go of an item uses the same hand as active item use.
        boolean handFree = client.currentScreen == null && !client.player.isUsingItem();
        if (handFree && effort.cycle() != 0) {
            cancelSustainedReach();
            var inventory = client.player.getInventory();
            inventory.scrollInHotbar(-MathHelper.clamp(effort.cycle(), -1, 1));
            client.player.networkHandler.sendPacket(new UpdateSelectedSlotC2SPacket(inventory.selectedSlot));
        }
        if (handFree && effort.release() && !client.player.getMainHandStack().isEmpty()) {
            cancelSustainedReach();
            client.player.dropSelectedItem(false);
        }
        boolean canMove = client.player.getHungerManager().getFoodLevel() > 0 && stamina.canMove();
        options.forwardKey.setPressed(canMove && effort.forward());
        options.backKey.setPressed(canMove && effort.backward());
        options.leftKey.setPressed(canMove && effort.left());
        options.rightKey.setPressed(canMove && effort.right());
        options.jumpKey.setPressed(canMove && stamina.canJump() && effort.jump());
        strideHolding = Math.min(stamina.effortTicks(), Math.max(1, effort.ticks()));
        options.sneakKey.setPressed(effort.crouch());
        tapReach = !stopUsing && effort.reach();
        if (client.currentScreen == null && effort.sustainedReach() == 1 && reachHolding == 0) {
            if (client.player.getMainHandStack().isEmpty()) {
                reachStarting = START_USE_TICKS;
                reachHolding = SUSTAIN_TICKS;
            } else {
                // Use what is in the hand without first reaching out to the thing under the gaze.
                if (!client.player.isUsingItem()) {
                    var result = client.interactionManager.interactItem(client.player, Hand.MAIN_HAND);
                    if (result.shouldSwingHand()) client.player.swingHand(Hand.MAIN_HAND);
                }
                if (client.player.isUsingItem()) reachHolding = SUSTAIN_TICKS;
            }
        }
        options.attackKey.setPressed(effort.touch());
        holding = Math.max(1, Math.min(8, effort.ticks()));
    }

    private static void releaseStride(MinecraftClient client) {
        var options = client.options;
        options.forwardKey.setPressed(false);
        options.backKey.setPressed(false);
        options.leftKey.setPressed(false);
        options.rightKey.setPressed(false);
        options.jumpKey.setPressed(false);
    }

    private void readVoice(MinecraftClient client) throws IOException {
        if (!ClientPlayNetworking.canSend(VocalPulse.ID) || !client.world.getTickManager().shouldTick()) return;
        Path inbox = home.resolve("voice.json");
        if (!Files.isRegularFile(inbox)) return;
        JsonObject turn = JsonParser.parseString(Files.readString(inbox)).getAsJsonObject();
        long sequence = turn.get("sequence").getAsLong();
        if (sequence <= newestVoice || client.world.getTime() > turn.get("until").getAsLong()) return;
        byte[] bands = Base64.getDecoder().decode(turn.get("bands").getAsString());
        if (!VocalPulse.effortSize(bands.length)) return;
        newestVoice = sequence;
        for (int offset = 0; offset < bands.length; offset += VocalPulse.FRAGMENT) {
            int end = Math.min(offset + VocalPulse.FRAGMENT, bands.length);
            ClientPlayNetworking.send(new VocalPulse(sequence, offset, bands.length, Arrays.copyOfRange(bands, offset, end)));
        }
    }

    private void release(MinecraftClient client) {
        cancelSustainedReach();
        releaseMomentary(client);
        client.options.useKey.setPressed(false);
    }

    private void cancelSustainedReach() {
        reachHolding = 0;
        reachStarting = 0;
    }

    private void releaseMomentary(MinecraftClient client) {
        tapReach = false;
        var options = client.options;
        for (var key : new net.minecraft.client.option.KeyBinding[] {
                 options.forwardKey, options.backKey, options.leftKey, options.rightKey, options.jumpKey,
                 options.sneakKey, options.attackKey
        }) {
            key.setPressed(false);
        }
    }

    private void expose(MinecraftClient client, boolean senses, boolean display,float fraction) throws IOException {
        JsonObject message = new JsonObject();
        if (senses) sampledFrames++;
        message.addProperty("frame",sampledFrames);
        message.addProperty("client_tick",age);
        message.addProperty("world_tick", client.world.getTime());
        message.addProperty("effort", newestCommand);
        var player = client.player;
        var speed = player.getVelocity();
        double relativeYaw = Math.toRadians(player.getYaw());
        message.add("body", HearthMod.JSON.toJsonTree(new double[] {
            -speed.x * Math.cos(relativeYaw) - speed.z * Math.sin(relativeYaw),
            speed.y,
            -speed.x * Math.sin(relativeYaw) + speed.z * Math.cos(relativeYaw),
            player.isOnGround() ? 1 : 0,
            player.horizontalCollision ? 1 : 0,
            player.hasVehicle() ? 1 : 0,
            sensation,
            comfort,
            stamina.fatigue(),
            player.getPitch() / 90.0,
            player.getMainHandStack().isEmpty() ? 0 : 1,
            player.isUsingItem() ? 1 : 0,
        }));
        BufferedImage light = senses ? new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB) : null;
        try (var image = ScreenshotRecorder.takeScreenshot(client.getFramebuffer())) {
            if (senses) {
                for (int row = 0; row < HEIGHT; row++) {
                    for (int x = 0; x < WIDTH; x++) {
                        int color = image.getColor(x * image.getWidth() / WIDTH, row * image.getHeight() / HEIGHT);
                        int rgb = ((color & 255) << 16) | (color & 0xff00) | ((color >> 16) & 255);
                        light.setRGB(x, row, rgb);
                    }
                }
            }
            if (display) {
                Path stage = home.resolve("view.tmp");
                image.writeTo(stage);
                Files.move(stage,home.resolve("view.png"),StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
            }
        }
        if (!senses) return;
        try (ByteArrayOutputStream encoded = new ByteArrayOutputStream()) {
            ImageIO.write(light, "png", encoded);
            message.addProperty("light", Base64.getEncoder().encodeToString(encoded.toByteArray()));
        }
        Path audioPath = home.resolve("sound.json");
        if (Files.isRegularFile(audioPath)) {
            JsonObject audio = JsonParser.parseString(Files.readString(audioPath)).getAsJsonObject();
            long sequence = audio.get("sequence").getAsLong();
            if (sequence != latestSound) {
                latestSound = sequence;
                message.addProperty("sound", audio.get("wave").getAsString());
            }
            message.addProperty("heard_sequence",latestSound);
        }
        byte[] print = visiblePrint(client, fraction).getBytes(StandardCharsets.UTF_8);
        if (print.length > 0) message.addProperty("text", Base64.getEncoder().encodeToString(print));
        Path stage = home.resolve("sense.tmp");
        Files.writeString(stage, HearthMod.JSON.toJson(message));
        Files.move(stage, home.resolve("sense.json"), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }

    private static String visiblePrint(MinecraftClient client, float fraction) {
        if (client.currentScreen instanceof LecternScreen lectern) {
            var handler = lectern.getScreenHandler();
            if (client.player.currentScreenHandler != handler) return "";
            var book = BookScreen.Contents.create(handler.getBookItem());
            if (book == null) return "";
            var page = book.getPage(handler.getPage());
            var lines = client.textRenderer.getTextHandler().wrapLines(page, 114, Style.EMPTY);
            // The vanilla book screen draws at most fourteen lines of the current page.
            return lines.size() <= 14 ? page.getString()
                : lines.stream().limit(14).map(StringVisitable::getString).collect(Collectors.joining("\n"));
        }
        if (client.currentScreen != null) return "";
        SignBlockEntity board = visibleSign(client, fraction);
        if (board == null) return "";
        var ink = board.isPlayerFacingFront(client.player) ? board.getFrontText() : board.getBackText();
        StringBuilder writing = new StringBuilder();
        for (int line = 0; line < 4; line++) {
            if (line > 0) writing.append('\n');
            writing.append(ink.getMessage(line, client.shouldFilterText()).getString());
        }
        return writing.toString().stripTrailing();
    }

    private static SignBlockEntity visibleSign(MinecraftClient client, float fraction) {
        var player = client.player;
        Vec3d eye = player.getCameraPosVec(fraction);
        for (int pitch : new int[]{0, -5, 5}) {
            for (int yaw : new int[]{0, -5, 5}) {
                Vec3d sight = Vec3d.fromPolar(player.getPitch() + pitch, player.getYaw() + yaw);
                var hit = client.world.raycast(new RaycastContext(eye, eye.add(sight.multiply(5.5)),
                    RaycastContext.ShapeType.OUTLINE, RaycastContext.FluidHandling.NONE, player));
                if (hit.getType() == HitResult.Type.BLOCK
                        && client.world.getBlockEntity(hit.getBlockPos()) instanceof SignBlockEntity board) return board;
            }
        }
        return null;
    }
}
